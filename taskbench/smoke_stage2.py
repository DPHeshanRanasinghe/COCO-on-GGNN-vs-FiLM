"""Bounded Stage-2 multi-config smoke & YOLOv8n detector-dev evaluation pipeline.

python -m taskbench.smoke_stage2 \
    --annotations PATH --train-images PATH \
    --split manifests/preflight_150a540/grouped_split_seed42.json \
    --subset manifests/gpu_smoke_685cb68/smoke_subset.json \
    --output PATH

Hard scientific boundaries:
- Official test set evaluation is DISABLED (never opens task_*_test.json).
- Pure standard-library at import time (lazy torch/PIL/numpy/open_clip/ultralytics/pycocotools imports).
- Reuses the exact saved 64-fit / 32-dev smoke subset verified against grouped_split_seed42.json.
- Shares ONE frozen MobileCLIP-S1/datacompdr encoder across all configs and detector crop caching,
  verifying weights_sha256_before == weights_sha256_after before and after every stage.
- Uses ONLY fit-only smoke-trained heads for all controlled checks. Historical film_final.pth is
  NEVER touched unless --historical-compat-checkpoint is explicitly passed, and even then is
  strictly quarantined (clean_dev_baseline=false, potential_dev_leakage_pre_grouped_split=true,
  compatibility_diagnostic_only=true; never compared as a dev baseline).
- Produces diagnostic smoke artifacts ONLY (contains_diagnostic_model_metrics=true,
  contains_benchmark_results=false, contains_official_test_results=false,
  official_test_evaluated=false, allow_nan=False).
"""

import argparse
from collections import defaultdict
from collections.abc import Mapping
import copy
import json
import math
import os
from pathlib import Path

from .config import (
    ExperimentConfig,
    TASK_NUMBERS,
    TASK_PROMPTS,
    config_to_contract,
    load_config,
    task_prompts_fingerprint,
)
from .detectors import (
    DetectorConfig,
    YOLOv8nDetectorAdapter,
    build_smoke_dev_candidate_cache,
    load_candidate_cache,
    save_candidate_cache,
)
from .evaluation import (
    evaluate_all_tasks,
    evaluate_detector_box_all_tasks,
    evaluate_oracle_selection_all_tasks,
    to_json_native,
)
from .manifest import build_run_manifest, sha256_file, write_run_manifest
from .smoke import (
    _cache_crop_embeddings,
    _clamp_box_xywh,
    _get_sample_for_cursor,
    _max_state_dict_diff,
    _set_deterministic_seeds,
    _write_strict_json,
    build_smoke_samples,
    load_verified_grouped_split,
)
from .validate_data import compute_split_fingerprint


DEFAULT_STAGE2_CONFIGS = (
    "configs/legacy_s1_ggnn.json",
    "configs/variant_b_s1_film_retain_neg.json",
    "configs/variant_c_s1_film_ext_conf.json",
)

DEFAULT_LEGACY_FILM_CONFIG = "configs/legacy_s1_film.json"
DEFAULT_SAVED_SPLIT_PATH = "manifests/preflight_150a540/grouped_split_seed42.json"
DEFAULT_SAVED_SUBSET_PATH = "manifests/gpu_smoke_685cb68/smoke_subset.json"
DEFAULT_SAVED_SUBSET_FINGERPRINT = (
    "48a39ec15c4efda43a5d843eb87f656bfde839e145d8423c4560f52f3b80436a"
)

STAGE2_BC_GT_EQUIVALENCE_ATOL = 1e-5
STAGE2_BC_GT_MAX_PARAM_ATOL = 1e-3
STAGE2_BC_IDENTICAL_WEIGHTS_GT_ATOL = 1e-6
STAGE2_BC_DETECTOR_DIVERGENCE_MIN_DIFF = 1e-6


def _log_progress(message: str) -> None:
    print(f"[smoke_stage2] {message}", flush=True)


def _reject_non_finite_json(token: str):
    raise ValueError(f"Non-finite JSON constant rejected: {token}")


def _load_strict_json(path: Path) -> dict:
    raw = json.loads(
        path.read_text(encoding="utf-8"),
        parse_constant=_reject_non_finite_json,
    )
    if not isinstance(raw, Mapping):
        raise ValueError(f"Expected JSON object in {path}")
    return dict(raw)


def _validate_split_mapping(split_data: Mapping) -> dict:
    """Validate an already-loaded grouped split mapping with full fingerprint & policy checks."""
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

    fit_ids = list(split_data["fit_image_ids"])
    dev_ids = list(split_data["dev_image_ids"])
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
            f"split_fingerprint mismatch: expected {expected_fp}, "
            f"found {split_data['split_fingerprint']}"
        )

    policy = split_data["train_only_policy"]
    if not isinstance(policy, Mapping):
        raise ValueError("train_only_policy must be a mapping")
    if policy.get("drawn_from") != "official_train_only":
        raise ValueError(
            "train_only_policy.drawn_from must be 'official_train_only', "
            f"got {policy.get('drawn_from')!r}"
        )
    if policy.get("official_test_excluded") is not True:
        raise ValueError("train_only_policy.official_test_excluded must be True")
    if policy.get("fit_dev_disjoint", True) is not True:
        raise ValueError("train_only_policy.fit_dev_disjoint must be True")
    if policy.get("test_overlap_count", 0) != 0:
        raise ValueError("train_only_policy.test_overlap_count must be 0")

    return dict(split_data)


def _validate_int_id_list(values, field_name: str) -> list[int]:
    if not isinstance(values, (list, tuple)) or not values:
        raise ValueError(f"{field_name} must be a non-empty list of integer image IDs")
    out: list[int] = []
    for item in values:
        if isinstance(item, bool) or not isinstance(item, int):
            raise ValueError(
                f"{field_name} must contain integer image IDs only, got {item!r}"
            )
        out.append(item)
    if len(set(out)) != len(out):
        raise ValueError(f"{field_name} contains duplicate image IDs")
    return out


def load_verified_smoke_subset(
    subset_path,
    split_data,
    *,
    expected_fingerprint: str | None = None,
) -> dict:
    """Load saved smoke_subset.json and verify fingerprint, split membership, and train-only policy.

    Verifies:
    - `smoke_subset_fingerprint` matches recomputed `compute_split_fingerprint(fit_image_ids, dev_image_ids)`
    - Optional `expected_fingerprint` match
    - `official_test_excluded == True`
    - `fit_image_ids` and `dev_image_ids` are non-empty, unique, disjoint, and strict subsets of
      the verified grouped split's `fit_image_ids` and `dev_image_ids`.
    """
    verified_split = (
        _validate_split_mapping(split_data)
        if isinstance(split_data, Mapping)
        else load_verified_grouped_split(split_data)
    )

    if isinstance(subset_path, Mapping):
        data = dict(subset_path)
    else:
        p = Path(subset_path)
        if not p.is_file():
            raise FileNotFoundError(f"Saved smoke subset file not found: {p}")
        data = _load_strict_json(p)

    required = (
        "smoke_subset_fingerprint",
        "fit_image_ids",
        "dev_image_ids",
        "official_test_excluded",
    )
    for key in required:
        if key not in data:
            raise ValueError(f"Saved smoke subset missing required key: {key}")

    if data["official_test_excluded"] is not True:
        raise ValueError("Saved smoke subset must have official_test_excluded == True")

    fit_ids = _validate_int_id_list(data["fit_image_ids"], "fit_image_ids")
    dev_ids = _validate_int_id_list(data["dev_image_ids"], "dev_image_ids")

    fit_set = set(fit_ids)
    dev_set = set(dev_ids)
    if fit_set & dev_set:
        raise ValueError("Saved smoke subset fit_image_ids and dev_image_ids are not disjoint")

    recomputed_fp = compute_split_fingerprint(fit_ids, dev_ids)
    if data["smoke_subset_fingerprint"] != recomputed_fp:
        raise ValueError(
            "smoke_subset_fingerprint mismatch: "
            f"expected {recomputed_fp}, found {data['smoke_subset_fingerprint']}"
        )
    if expected_fingerprint is not None and recomputed_fp != expected_fingerprint:
        raise ValueError(
            "smoke_subset_fingerprint does not match expected_fingerprint: "
            f"expected {expected_fingerprint}, found {recomputed_fp}"
        )

    split_fit_set = set(verified_split["fit_image_ids"])
    split_dev_set = set(verified_split["dev_image_ids"])
    if not fit_set.issubset(split_fit_set):
        escaped = sorted(fit_set - split_fit_set)[:5]
        raise ValueError(
            f"Saved smoke subset fit_image_ids escaped grouped split fit pool (e.g. {escaped})"
        )
    if not dev_set.issubset(split_dev_set):
        escaped = sorted(dev_set - split_dev_set)[:5]
        raise ValueError(
            f"Saved smoke subset dev_image_ids escaped grouped split dev pool (e.g. {escaped})"
        )

    return dict(data)


def _resolve_configs(configs, repo_root) -> list[ExperimentConfig]:
    resolved: list[ExperimentConfig] = []
    seen_names: set[str] = set()
    root_path = Path(repo_root).resolve()

    for item in configs:
        if isinstance(item, ExperimentConfig):
            cfg = item
            cfg.validate()
        else:
            p = Path(item)
            if not p.is_absolute() and not p.is_file():
                p = root_path / p
            cfg = load_config(p)
        if cfg.name in seen_names:
            raise ValueError(f"Duplicate config name in Stage-2 run: {cfg.name!r}")
        seen_names.add(cfg.name)
        resolved.append(cfg)

    if not resolved:
        raise ValueError("At least one ExperimentConfig is required for Stage-2 smoke")

    ref = resolved[0]
    for cfg in resolved[1:]:
        for field in (
            "encoder_model",
            "encoder_pretrained",
            "feature_dim",
            "preprocessing_id",
        ):
            if getattr(cfg, field) != getattr(ref, field):
                raise ValueError(
                    f"Config {cfg.name!r} has mismatched {field}={getattr(cfg, field)!r} "
                    f"vs {ref.name!r} {field}={getattr(ref, field)!r}; "
                    "Stage-2 requires a single shared frozen encoder contract."
                )
    return resolved


def _mean_state_dict_diff(state_a, state_b) -> float:
    import torch

    if set(state_a.keys()) != set(state_b.keys()):
        raise ValueError("state_dict keys do not match")
    total_abs = 0.0
    total_elems = 0
    for key in state_a:
        diff = torch.abs(
            state_a[key].detach().cpu().float() - state_b[key].detach().cpu().float()
        )
        total_abs += float(diff.sum().item())
        total_elems += int(diff.numel())
    return total_abs / total_elems if total_elems > 0 else 0.0


def _run_stage2_training_steps(
    *,
    head,
    optimizer,
    criterion,
    config: ExperimentConfig,
    fit_samples,
    text_feats,
    embedding_cache,
    encoder,
    device,
    start_step: int,
    end_step: int,
    start_cursor: int,
    on_step_end=None,
):
    import torch
    from .encoders import assert_module_frozen
    from .models import FiLMScorer, fuse_ggnn_features

    head.train()
    logs = []
    cursor = start_cursor

    for step in range(start_step + 1, end_step + 1):
        epoch, sample = _get_sample_for_cursor(fit_samples, cursor, config.seed)
        cursor += 1

        anns = sample["annotations"]
        img_path = sample["image_path"]
        img_feats = torch.stack(
            [embedding_cache[(img_path, tuple(a["bbox"]))] for a in anns], dim=0
        ).to(device=device, dtype=torch.float32)
        text_feat = text_feats[sample["task_id"]].to(device=device, dtype=torch.float32)
        det_scores = torch.ones((len(anns),), dtype=torch.float32, device=device)
        labels = torch.tensor(
            [float(a["category_id"]) for a in anns], dtype=torch.float32, device=device
        )

        if isinstance(head, FiLMScorer):
            out = head(img_feats, text_feat, det_scores)
        else:
            fused = fuse_ggnn_features(img_feats, text_feat)
            out = head(fused, det_scores)

        loss = criterion(out, labels)
        if not torch.isfinite(loss).item():
            raise RuntimeError(
                f"[{config.name}] Non-finite training loss at step {step}: {loss.item()}"
            )

        optimizer.zero_grad(set_to_none=True)
        loss.backward()

        grad_sq_sum = 0.0
        for name, param in head.named_parameters():
            if not param.requires_grad:
                continue
            if param.grad is None:
                raise RuntimeError(
                    f"[{config.name}] Missing gradient for parameter '{name}' at step {step}"
                )
            if not torch.isfinite(param.grad).all():
                raise RuntimeError(
                    f"[{config.name}] Non-finite gradient for parameter '{name}' at step {step}"
                )
            grad_sq_sum += float(param.grad.detach().pow(2).sum().item())

        assert_module_frozen(encoder.module)
        optimizer.step()

        record = {
            "step": step,
            "epoch": epoch,
            "sample_cursor": cursor,
            "task_id": sample["task_id"],
            "image_id": sample["image_id"],
            "pair_type": sample["pair_type"],
            "num_boxes": len(anns),
            "num_preferred": sum(int(a["category_id"] == 1) for a in anns),
            "loss": float(loss.detach().item()),
            "grad_norm": math.sqrt(grad_sq_sum),
            "encoder_frozen": True,
        }
        logs.append(record)
        if on_step_end is not None:
            on_step_end(step=step, epoch=epoch, cursor=cursor, record=record)

    return logs, cursor


def _score_gt_dev_samples(
    *,
    head,
    cfg: ExperimentConfig,
    dev_samples,
    raw_tasks_subset,
    text_feats,
    embedding_cache,
    torch_device,
):
    """Score GT dev boxes (det_scores == 1.0) and return task_payloads + per-box outputs."""
    import torch
    from .models import score_candidates

    dev_by_task = defaultdict(list)
    for sample in dev_samples:
        dev_by_task[sample["task_id"]].append(sample)

    task_payloads = {}
    per_box_probs = {}
    per_box_scores = {}

    head.eval()
    with torch.no_grad():
        for task_id in TASK_NUMBERS:
            processed_ids = []
            detections = []
            task_text = text_feats[task_id].to(device=torch_device, dtype=torch.float32)
            for sample in dev_by_task[task_id]:
                processed_ids.append(sample["image_id"])
                anns = sample["annotations"]
                if not anns:
                    continue
                img_feats = torch.stack(
                    [embedding_cache[(sample["image_path"], tuple(a["bbox"]))] for a in anns],
                    dim=0,
                ).to(device=torch_device, dtype=torch.float32)
                det_scores = torch.ones((len(anns),), dtype=torch.float32, device=torch_device)
                _, probs, final_scores = score_candidates(
                    head, cfg, img_feats, task_text, det_scores
                )
                prob_list = probs.detach().cpu().tolist()
                score_list = final_scores.detach().cpu().tolist()
                for ann, prob_val, score_val in zip(anns, prob_list, score_list):
                    box_key = (task_id, sample["image_id"], ann["id"])
                    per_box_probs[box_key] = float(prob_val)
                    per_box_scores[box_key] = float(score_val)
                    detections.append(
                        {
                            "image_id": sample["image_id"],
                            "category_id": 1,
                            "bbox": list(ann["bbox"]),
                            "score": float(score_val),
                        }
                    )
            task_payloads[task_id] = {
                "raw_task_data": raw_tasks_subset[task_id],
                "detections": detections,
                "processed_image_ids": processed_ids,
            }

    return task_payloads, per_box_probs, per_box_scores


def verify_bc_gt_equivalence(
    b_result: dict,
    c_result: dict,
    *,
    dev_samples,
    raw_tasks_subset,
    text_feats,
    gt_embedding_cache,
    torch_device,
    atol: float = STAGE2_BC_GT_EQUIVALENCE_ATOL,
    max_param_atol: float = STAGE2_BC_GT_MAX_PARAM_ATOL,
) -> dict:
    """Verify training & GT-dev equivalence between Variant B and Variant C (det_scores == 1.0)."""
    from .models import build_head

    max_init_diff = _max_state_dict_diff(b_result["init_state"], c_result["init_state"])
    if max_init_diff != 0.0:
        raise RuntimeError(
            "Variant B and C initial weights must be identical, "
            f"got max_abs_init_param_diff={max_init_diff}"
        )

    b_steps = b_result["step_logs"]
    c_steps = c_result["step_logs"]
    if len(b_steps) != len(c_steps):
        raise RuntimeError(
            f"Variant B and C step counts differ: {len(b_steps)} vs {len(c_steps)}"
        )
    for b_rec, c_rec in zip(b_steps, c_steps):
        if (
            b_rec["step"] != c_rec["step"]
            or b_rec["task_id"] != c_rec["task_id"]
            or b_rec["image_id"] != c_rec["image_id"]
        ):
            raise RuntimeError(
                f"Variant B and C training sample order diverged at step {b_rec['step']}: "
                f"B=({b_rec['task_id']},{b_rec['image_id']}) vs C=({c_rec['task_id']},{c_rec['image_id']})"
            )

    max_step_loss_diff = max(
        abs(a["loss"] - b["loss"]) for a, b in zip(b_steps, c_steps)
    )
    max_final_param_diff = _max_state_dict_diff(
        b_result["final_state"], c_result["final_state"]
    )
    mean_final_param_diff = _mean_state_dict_diff(
        b_result["final_state"], c_result["final_state"]
    )

    b_probs = b_result["gt_dev_probs"]
    c_probs = c_result["gt_dev_probs"]
    b_scores = b_result["gt_dev_scores"]
    c_scores = c_result["gt_dev_scores"]
    if set(b_probs.keys()) != set(c_probs.keys()) or set(b_scores.keys()) != set(c_scores.keys()):
        raise RuntimeError("Variant B and C GT dev evaluation box keys do not match")

    max_gt_prob_diff = (
        max(abs(b_probs[k] - c_probs[k]) for k in b_probs) if b_probs else 0.0
    )
    max_gt_score_diff = (
        max(abs(b_scores[k] - c_scores[k]) for k in b_scores) if b_scores else 0.0
    )
    max_gt_ap50_diff = abs(
        float(b_result["gt_dev_eval"]["macro_ap50"])
        - float(c_result["gt_dev_eval"]["macro_ap50"])
    )

    # Identical-weights GT-dev check: load B's final weights into a C head and score GT boxes (confs=1.0).
    c_from_b_head = build_head(c_result["config"]).to(torch_device)
    c_from_b_head.load_state_dict(b_result["final_state"], strict=True)
    _, c_from_b_probs, c_from_b_scores = _score_gt_dev_samples(
        head=c_from_b_head,
        cfg=c_result["config"],
        dev_samples=dev_samples,
        raw_tasks_subset=raw_tasks_subset,
        text_feats=text_feats,
        embedding_cache=gt_embedding_cache,
        torch_device=torch_device,
    )
    identical_weights_gt_prob_diff = (
        max(abs(b_probs[k] - c_from_b_probs[k]) for k in b_probs) if b_probs else 0.0
    )
    identical_weights_gt_score_diff = (
        max(abs(b_scores[k] - c_from_b_scores[k]) for k in b_scores) if b_scores else 0.0
    )

    passed = (
        max_init_diff == 0.0
        and max_step_loss_diff <= atol
        and mean_final_param_diff <= atol
        and max_final_param_diff <= max_param_atol
        and max_gt_prob_diff <= atol
        and max_gt_score_diff <= atol
        and identical_weights_gt_prob_diff <= STAGE2_BC_IDENTICAL_WEIGHTS_GT_ATOL
        and identical_weights_gt_score_diff <= STAGE2_BC_IDENTICAL_WEIGHTS_GT_ATOL
    )
    summary = {
        "atol": float(atol),
        "max_param_atol": float(max_param_atol),
        "identical_weights_atol": float(STAGE2_BC_IDENTICAL_WEIGHTS_GT_ATOL),
        "compared_steps": len(b_steps),
        "compared_gt_dev_boxes": len(b_scores),
        "max_abs_init_param_diff": float(max_init_diff),
        "max_abs_step_loss_diff": float(max_step_loss_diff),
        "mean_abs_final_param_diff": float(mean_final_param_diff),
        "max_abs_final_param_diff": float(max_final_param_diff),
        "max_abs_gt_dev_prob_diff": float(max_gt_prob_diff),
        "max_abs_gt_dev_score_diff": float(max_gt_score_diff),
        "max_abs_gt_dev_macro_ap50_diff": float(max_gt_ap50_diff),
        "identical_weights_max_abs_gt_dev_prob_diff": float(identical_weights_gt_prob_diff),
        "identical_weights_max_abs_gt_dev_score_diff": float(identical_weights_gt_score_diff),
        "bc_gt_equivalence_passed": bool(passed),
        "note": (
            "On GT boxes (det_scores == 1.0), B (Sigmoid+BCE, internal+external conf) and "
            "C (logits+BCEWithLogits, external-only conf) are mathematically equivalent. "
            "Single-weight max_abs_final_param_diff uses max_param_atol=1e-3 to allow benign "
            "Adam 1/(sqrt(v)+1e-8) amplification of 1-ULP float32 gradient differences on "
            "near-zero ReLU units while step losses, mean param diff, and GT dev scores "
            "must all stay within tight atol=1e-5."
        ),
    }
    if not passed:
        raise RuntimeError(
            f"Variant B vs C GT-confidence equivalence check FAILED: {summary}"
        )
    return summary


def _cache_detector_candidate_embeddings(
    candidate_cache: dict,
    train_images_dir,
    encoder,
    *,
    batch_size: int = 64,
):
    """Pre-encode all unique detector candidate crops once with the frozen encoder.

    NEVER silently substitutes a whole-image crop if a candidate box is degenerate.
    """
    from PIL import Image
    import torch

    images_root = Path(train_images_dir).resolve()
    embedding_cache = {}
    total_unique_crops = 0

    for img_id in candidate_cache["image_ids"]:
        entry = candidate_cache["images"][str(img_id)]
        cands = entry["candidates"]
        if not cands:
            continue

        img_path = (images_root / entry["file_name"]).resolve()
        if not img_path.is_relative_to(images_root):
            raise ValueError(
                f"Candidate cache image path escapes train_images_dir: {entry['file_name']}"
            )
        if not img_path.is_file():
            raise FileNotFoundError(
                f"Smoke-dev image missing on disk (image_id={img_id}): {img_path}"
            )

        unique_boxes = sorted({tuple(float(v) for v in c["bbox"]) for c in cands})
        crops = []
        valid_boxes = []
        with Image.open(img_path) as img:
            rgb_img = img.convert("RGB")
            img_w, img_h = rgb_img.size
            for box_key in unique_boxes:
                _, (x1, y1, x2, y2), is_deg, reason = _clamp_box_xywh(
                    box_key, img_w, img_h
                )
                if is_deg:
                    raise ValueError(
                        "Degenerate detector candidate box reached crop encoder "
                        f"(image_id={img_id}, bbox={box_key}, reason={reason}); "
                        "will NOT substitute whole image"
                    )
                crops.append(rgb_img.crop((x1, y1, x2, y2)))
                valid_boxes.append(box_key)

        with torch.no_grad():
            for start in range(0, len(crops), batch_size):
                batch_crops = crops[start : start + batch_size]
                batch_boxes = valid_boxes[start : start + batch_size]
                feats = encoder.encode_crops(batch_crops).detach().to(
                    dtype=torch.float32, device="cpu"
                )
                if not torch.isfinite(feats).all():
                    raise RuntimeError(
                        f"Frozen encoder produced non-finite detector crop embeddings for image_id={img_id}"
                    )
                for box_key, vec in zip(batch_boxes, feats):
                    embedding_cache[(img_id, box_key)] = vec
                    total_unique_crops += 1

    return embedding_cache, total_unique_crops


def _score_detector_cache_with_head(
    *,
    head,
    cfg: ExperimentConfig,
    dev_bundle: dict,
    candidate_cache: dict,
    text_feats: dict,
    det_embedding_cache: dict,
    torch_device,
):
    """Score the shared 32-image smoke-dev candidate cache with one head across all 14 tasks.

    Preserves empty-candidate images and negative-only/annotation-free pairs cleanly.
    """
    import torch
    from .models import score_candidates

    raw_tasks_subset = dev_bundle["raw_tasks_subset"]
    task_payloads = {}
    per_candidate_outputs = {}

    head.eval()
    with torch.no_grad():
        for task_id in TASK_NUMBERS:
            raw_task = raw_tasks_subset[task_id]
            task_text = text_feats[task_id].to(device=torch_device, dtype=torch.float32)

            pref_by_image = defaultdict(list)
            for ann in raw_task["annotations"]:
                if ann["category_id"] == 1 and int(ann.get("iscrowd", 0)) == 0:
                    pref_by_image[ann["image_id"]].append(list(ann["bbox"]))

            processed_ids = []
            detections = []
            selection_records = []

            for im in raw_task["images"]:
                img_id = im["id"]
                processed_ids.append(img_id)
                cache_key = str(img_id)
                if cache_key not in candidate_cache["images"]:
                    raise ValueError(
                        f"Smoke-dev image_id={img_id} (task {task_id}) missing from candidate cache"
                    )
                cands = candidate_cache["images"][cache_key]["candidates"]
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

                img_feats = torch.stack(
                    [
                        det_embedding_cache[(img_id, tuple(float(v) for v in c["bbox"]))]
                        for c in cands
                    ],
                    dim=0,
                ).to(device=torch_device, dtype=torch.float32)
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

                scored_cands = []
                for cand, prob_val, score_val in zip(cands, prob_list, score_list):
                    cand_bbox = [float(v) for v in cand["bbox"]]
                    score_f = float(score_val)
                    prob_f = float(prob_val)
                    conf_f = float(cand["score"])
                    per_candidate_outputs[(task_id, img_id, int(cand["candidate_index"]))] = {
                        "det_conf": conf_f,
                        "prob": prob_f,
                        "score": score_f,
                    }
                    detections.append(
                        {
                            "image_id": img_id,
                            "category_id": 1,
                            "bbox": cand_bbox,
                            "score": score_f,
                        }
                    )
                    scored_cands.append({"bbox": cand_bbox, "score": score_f})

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
                "detections": detections,
                "processed_image_ids": processed_ids,
                "selection_records": selection_records,
            }

    return task_payloads, per_candidate_outputs


def verify_bc_detector_divergence(
    b_result: dict,
    c_result: dict,
    *,
    dev_bundle: dict,
    candidate_cache: dict,
    text_feats: dict,
    det_embedding_cache: dict,
    torch_device,
    min_diff: float = STAGE2_BC_DETECTOR_DIVERGENCE_MIN_DIFF,
) -> dict:
    """Verify B and C diverge as designed on detector candidates with det_conf < 1.0."""
    from .models import build_head

    b_out = b_result["detector_dev_outputs"]
    c_out = c_result["detector_dev_outputs"]
    if set(b_out.keys()) != set(c_out.keys()):
        raise RuntimeError("Variant B and C detector candidate keys do not match")

    non_unit_keys = [
        k for k, v in b_out.items() if 0.0 < float(v["det_conf"]) < 1.0
    ]
    unit_keys = [
        k for k, v in b_out.items() if abs(float(v["det_conf"]) - 1.0) <= 1e-12
    ]

    if not non_unit_keys:
        raise RuntimeError(
            "Cannot verify B vs C detector confidence divergence: candidate cache "
            "contains zero candidates with 0 < conf < 1.0"
        )

    prob_diffs = [abs(b_out[k]["prob"] - c_out[k]["prob"]) for k in non_unit_keys]
    score_diffs = [abs(b_out[k]["score"] - c_out[k]["score"]) for k in non_unit_keys]
    non_unit_confs = [float(b_out[k]["det_conf"]) for k in non_unit_keys]

    max_prob_diff = max(prob_diffs)
    max_score_diff = max(score_diffs)
    mean_score_diff = sum(score_diffs) / len(score_diffs)

    # Identical-weights detector divergence check: load B's final weights into a C head
    # so we prove divergence comes strictly from internal_confidence=True vs False.
    c_from_b_head = build_head(c_result["config"]).to(torch_device)
    c_from_b_head.load_state_dict(b_result["final_state"], strict=True)
    _, c_from_b_out = _score_detector_cache_with_head(
        head=c_from_b_head,
        cfg=c_result["config"],
        dev_bundle=dev_bundle,
        candidate_cache=candidate_cache,
        text_feats=text_feats,
        det_embedding_cache=det_embedding_cache,
        torch_device=torch_device,
    )
    identical_weights_score_diffs = [
        abs(b_out[k]["score"] - c_from_b_out[k]["score"]) for k in non_unit_keys
    ]
    identical_weights_max_score_diff = max(identical_weights_score_diffs)

    unit_max_score_diff = (
        max(abs(b_out[k]["score"] - c_out[k]["score"]) for k in unit_keys)
        if unit_keys
        else None
    )

    diverged = (
        max_score_diff > min_diff
        and identical_weights_max_score_diff > min_diff
    )
    summary = {
        "min_divergence_threshold": float(min_diff),
        "total_scored_candidates": len(b_out),
        "num_non_unit_conf_candidates": len(non_unit_keys),
        "num_unit_conf_candidates": len(unit_keys),
        "min_non_unit_conf": min(non_unit_confs),
        "max_non_unit_conf": max(non_unit_confs),
        "max_abs_detector_prob_diff": float(max_prob_diff),
        "max_abs_detector_score_diff": float(max_score_diff),
        "mean_abs_detector_score_diff": float(mean_score_diff),
        "identical_weights_max_abs_detector_score_diff": float(
            identical_weights_max_score_diff
        ),
        "unit_conf_max_abs_detector_score_diff": (
            float(unit_max_score_diff) if unit_max_score_diff is not None else None
        ),
        "bc_detector_divergence_observed": bool(diverged),
    }
    if not diverged:
        raise RuntimeError(
            "Variant B vs C failed to diverge on non-unit detector confidences (confs < 1.0): "
            f"{summary}"
        )
    return summary


def _train_and_verify_single_config(
    *,
    cfg: ExperimentConfig,
    annotations_dir,
    train_images_dir,
    subset: dict,
    split_data: dict,
    dev_bundle: dict,
    text_feats: dict,
    gt_embedding_cache: dict,
    encoder,
    encoder_hash_before: str,
    prompts_fp: str,
    max_steps: int,
    resume_check_step: int,
    torch_device,
    resolved_device: str,
    cfg_out_dir: Path,
    coco_cls=None,
    cocoeval_cls=None,
) -> dict:
    """Train one fit-only smoke head, verify all parity/retention gates, and run GT-box dev eval."""
    import torch
    import torch.nn as nn

    from .checkpoints import (
        capture_rng_state,
        load_checkpoint,
        restore_rng_state,
        save_checkpoint,
    )
    from .encoders import assert_module_frozen, compute_module_weights_sha256
    from .models import build_head, score_candidates

    cfg_out_dir.mkdir(parents=True, exist_ok=True)
    cfg_json_path = _write_strict_json(cfg_out_dir / "config.json", cfg.to_dict())

    assert_module_frozen(encoder.module)
    if compute_module_weights_sha256(encoder.module) != encoder_hash_before:
        raise RuntimeError(
            f"[{cfg.name}] Frozen encoder weights changed before config run"
        )

    fit_bundle = build_smoke_samples(
        annotations_dir,
        train_images_dir,
        subset["fit_image_ids"],
        split_role="fit",
        retain_negative_pairs=cfg.retain_negative_pairs,
    )
    fit_samples = fit_bundle["samples"]
    dev_samples = dev_bundle["samples"]
    if not fit_samples:
        raise ValueError(f"[{cfg.name}] No fit samples retained for smoke training")

    fit_ledger = fit_bundle["ledger"]
    retained_neg_only_pairs = sum(
        1 for s in fit_samples if s["pair_type"] == "negative_only"
    )
    retained_pos_pairs = sum(1 for s in fit_samples if s["pair_type"] == "positive")

    contract = config_to_contract(
        cfg,
        encoder_weights_sha256=encoder_hash_before,
        dataset_fingerprint=split_data["dataset_fingerprint"],
        task_prompts_fingerprint=prompts_fp,
    )

    _set_deterministic_seeds(cfg.seed)
    head = build_head(cfg).to(torch_device)
    init_state = copy.deepcopy(head.state_dict())
    param_count = sum(p.numel() for p in head.parameters())
    optimizer = torch.optim.Adam(head.parameters(), lr=cfg.lr)
    criterion = nn.BCELoss() if cfg.loss_type == "bce" else nn.BCEWithLogitsLoss()

    mid_ckpt_path = cfg_out_dir / f"checkpoint_step{resume_check_step}.pt"
    final_ckpt_path = cfg_out_dir / "checkpoint_final.pt"

    _log_progress(
        f"[{cfg.name}] Training head_id={cfg.head_id} (params={param_count}, "
        f"retain_neg={cfg.retain_negative_pairs}, fit_retained={len(fit_samples)}, "
        f"dropped_neg={fit_ledger['dropped_negative_only_pairs']}, max_steps={max_steps})"
    )

    def _on_step(step, epoch, cursor, record):
        if step in (1, resume_check_step, max_steps) or (step % 25 == 0):
            _log_progress(
                f"[{cfg.name}] Step {step}/{max_steps}: loss={record['loss']:.6f}, "
                f"grad_norm={record['grad_norm']:.6f}, task={record['task_id']}, "
                f"pair_type={record['pair_type']}"
            )
        if step == resume_check_step:
            save_checkpoint(
                mid_ckpt_path,
                head,
                contract,
                optimizer=optimizer,
                epoch=epoch,
                global_step=step,
                rng_state=capture_rng_state(),
                sample_cursor=cursor,
                extra={
                    "stage": "smoke_stage2",
                    "smoke_subset_fingerprint": subset["smoke_subset_fingerprint"],
                },
            )
        elif step == max_steps:
            save_checkpoint(
                final_ckpt_path,
                head,
                contract,
                optimizer=optimizer,
                epoch=epoch,
                global_step=step,
                rng_state=capture_rng_state(),
                sample_cursor=cursor,
                extra={
                    "stage": "smoke_stage2",
                    "smoke_subset_fingerprint": subset["smoke_subset_fingerprint"],
                },
            )

    step_logs, _ = _run_stage2_training_steps(
        head=head,
        optimizer=optimizer,
        criterion=criterion,
        config=cfg,
        fit_samples=fit_samples,
        text_feats=text_feats,
        embedding_cache=gt_embedding_cache,
        encoder=encoder,
        device=torch_device,
        start_step=0,
        end_step=max_steps,
        start_cursor=0,
        on_step_end=_on_step,
    )

    encoder_hash_after = compute_module_weights_sha256(encoder.module)
    assert_module_frozen(encoder.module)
    if encoder_hash_after != encoder_hash_before:
        raise RuntimeError(
            f"[{cfg.name}] Frozen encoder weights changed during training: "
            f"{encoder_hash_before} != {encoder_hash_after}"
        )

    final_state = copy.deepcopy(head.state_dict())
    max_param_delta_from_init = _max_state_dict_diff(init_state, final_state)
    if max_param_delta_from_init <= 0.0:
        raise RuntimeError(f"[{cfg.name}] Smoke training produced zero parameter updates")

    steps_on_negative_only_pairs = sum(
        1 for rec in step_logs if rec["pair_type"] == "negative_only"
    )
    steps_on_positive_pairs = sum(
        1 for rec in step_logs if rec["pair_type"] == "positive"
    )

    if cfg.retain_negative_pairs:
        if fit_ledger["dropped_negative_only_pairs"] != 0:
            raise RuntimeError(
                f"[{cfg.name}] retain_negative_pairs=True but dropped_negative_only_pairs="
                f"{fit_ledger['dropped_negative_only_pairs']}"
            )
        if fit_ledger["negative_only_pairs"] > 0 and retained_neg_only_pairs == 0:
            raise RuntimeError(
                f"[{cfg.name}] retain_negative_pairs=True but zero negative-only fit pairs retained"
            )
        if retained_neg_only_pairs > 0 and steps_on_negative_only_pairs <= 0:
            raise RuntimeError(
                f"[{cfg.name}] retain_negative_pairs=True with {retained_neg_only_pairs} "
                "negative-only pairs, but steps_on_negative_only_pairs == 0"
            )
    else:
        if fit_ledger["negative_only_pairs"] > 0 and fit_ledger["dropped_negative_only_pairs"] <= 0:
            raise RuntimeError(
                f"[{cfg.name}] retain_negative_pairs=False but negative-only fit pairs were not dropped"
            )
        if retained_neg_only_pairs != 0 or steps_on_negative_only_pairs != 0:
            raise RuntimeError(
                f"[{cfg.name}] retain_negative_pairs=False but negative-only fit pairs were trained on"
            )

    negative_pair_retention_audit = {
        "retain_negative_pairs": cfg.retain_negative_pairs,
        "fit_declared_negative_only_pairs": fit_ledger["negative_only_pairs"],
        "fit_dropped_negative_only_pairs": fit_ledger["dropped_negative_only_pairs"],
        "fit_retained_negative_only_pairs": retained_neg_only_pairs,
        "fit_retained_positive_pairs": retained_pos_pairs,
        "steps_on_negative_only_pairs": steps_on_negative_only_pairs,
        "steps_on_positive_pairs": steps_on_positive_pairs,
        "verified": True,
    }

    losses = [entry["loss"] for entry in step_logs]
    step_log_payload = {
        "config_name": cfg.name,
        "head_id": cfg.head_id,
        "diagnostic_smoke_only": True,
        "contains_diagnostic_model_metrics": True,
        "contains_benchmark_results": False,
        "contains_official_test_results": False,
        "official_test_evaluated": False,
        "max_steps": max_steps,
        "resume_check_step": resume_check_step,
        "all_losses_finite": all(math.isfinite(x) for x in losses),
        "all_grads_finite": all(math.isfinite(e["grad_norm"]) for e in step_logs),
        "first_loss": losses[0],
        "final_loss": losses[-1],
        "min_loss": min(losses),
        "max_loss": max(losses),
        "max_param_delta_from_init": max_param_delta_from_init,
        "negative_pair_retention_audit": negative_pair_retention_audit,
        "steps": step_logs,
    }
    step_log_path = _write_strict_json(cfg_out_dir / "step_log.json", step_log_payload)

    # Checkpoint reload parity & mutated-contract rejection.
    reloaded_head = build_head(cfg).to(torch_device)
    load_checkpoint(
        final_ckpt_path, reloaded_head, contract, map_location=resolved_device
    )
    reload_param_diff = _max_state_dict_diff(final_state, reloaded_head.state_dict())
    if reload_param_diff != 0.0:
        raise RuntimeError(
            f"[{cfg.name}] Reloaded checkpoint parameters differ: max_abs_diff={reload_param_diff}"
        )

    probe_sample = next((s for s in dev_samples if s["annotations"]), fit_samples[0])
    probe_img_feats = torch.stack(
        [
            gt_embedding_cache[(probe_sample["image_path"], tuple(a["bbox"]))]
            for a in probe_sample["annotations"]
        ],
        dim=0,
    ).to(device=torch_device, dtype=torch.float32)
    probe_text_feat = text_feats[probe_sample["task_id"]].to(
        device=torch_device, dtype=torch.float32
    )
    probe_confs = torch.ones(
        (len(probe_sample["annotations"]),), dtype=torch.float32, device=torch_device
    )
    head.eval()
    reloaded_head.eval()
    with torch.no_grad():
        _, _, orig_scores = score_candidates(
            head, cfg, probe_img_feats, probe_text_feat, probe_confs
        )
        _, _, reload_scores = score_candidates(
            reloaded_head, cfg, probe_img_feats, probe_text_feat, probe_confs
        )
    reload_probe_diff = float(torch.max(torch.abs(orig_scores - reload_scores)).item())
    if reload_probe_diff != 0.0:
        raise RuntimeError(
            f"[{cfg.name}] Reloaded checkpoint probe differs: max_abs_diff={reload_probe_diff}"
        )

    mutated_contract = {
        **contract,
        "score_semantics": (
            "logits_bce_with_logits"
            if contract["score_semantics"] == "prob_sigmoid_in_head"
            else "prob_sigmoid_in_head"
        ),
    }
    mutated_rejected = False
    try:
        load_checkpoint(
            final_ckpt_path,
            build_head(cfg).to(torch_device),
            mutated_contract,
            map_location=resolved_device,
        )
    except ValueError:
        mutated_rejected = True
    if not mutated_rejected:
        raise RuntimeError(
            f"[{cfg.name}] Mutated checkpoint contract was NOT rejected by load_checkpoint"
        )

    # Interrupted / resumed training parity (resume_check_step -> max_steps).
    resumed_head = build_head(cfg).to(torch_device)
    resumed_opt = torch.optim.Adam(resumed_head.parameters(), lr=cfg.lr)
    ckpt_mid = load_checkpoint(
        mid_ckpt_path, resumed_head, contract, map_location=resolved_device
    )
    resumed_opt.load_state_dict(ckpt_mid["optimizer_state_dict"])
    restore_rng_state(ckpt_mid["rng_state"])
    resumed_logs, _ = _run_stage2_training_steps(
        head=resumed_head,
        optimizer=resumed_opt,
        criterion=criterion,
        config=cfg,
        fit_samples=fit_samples,
        text_feats=text_feats,
        embedding_cache=gt_embedding_cache,
        encoder=encoder,
        device=torch_device,
        start_step=resume_check_step,
        end_step=max_steps,
        start_cursor=ckpt_mid["sample_cursor"],
    )

    uninterrupted_tail = step_logs[resume_check_step:max_steps]
    max_step_loss_diff = max(
        abs(a["loss"] - b["loss"]) for a, b in zip(uninterrupted_tail, resumed_logs)
    )
    max_resumed_param_diff = _max_state_dict_diff(final_state, resumed_head.state_dict())
    if max_step_loss_diff > 1e-5 or max_resumed_param_diff > 1e-5:
        raise RuntimeError(
            f"[{cfg.name}] Interrupted/resumed training parity failed: "
            f"max_abs_step_loss_diff={max_step_loss_diff}, "
            f"max_abs_final_param_diff={max_resumed_param_diff}"
        )

    # GT-box dev diagnostic evaluation via shared evaluate_all_tasks.
    gt_task_payloads, gt_dev_probs, gt_dev_scores = _score_gt_dev_samples(
        head=reloaded_head,
        cfg=cfg,
        dev_samples=dev_samples,
        raw_tasks_subset=dev_bundle["raw_tasks_subset"],
        text_feats=text_feats,
        embedding_cache=gt_embedding_cache,
        torch_device=torch_device,
    )
    gt_eval_raw = evaluate_all_tasks(
        gt_task_payloads,
        coco_cls=coco_cls,
        cocoeval_cls=cocoeval_cls,
    )
    gt_dev_eval = to_json_native(
        {
            "config_name": cfg.name,
            "head_id": cfg.head_id,
            "diagnostic_smoke_only": True,
            "contains_diagnostic_model_metrics": True,
            "contains_benchmark_results": False,
            "contains_official_test_results": False,
            "official_test_evaluated": False,
            "eval_mode": "smoke_dev_gt_boxes_diagnostic_only",
            "warning": (
                "Bounded Stage-2 smoke-dev GT-box diagnostic evaluation only. "
                "NOT a benchmark performance result and NOT comparable to official test AP50."
            ),
            "smoke_subset_fingerprint": subset["smoke_subset_fingerprint"],
            "dataset_fingerprint": split_data["dataset_fingerprint"],
            "split_fingerprint": split_data["split_fingerprint"],
            **gt_eval_raw,
        }
    )
    gt_dev_eval_path = _write_strict_json(cfg_out_dir / "gt_dev_eval.json", gt_dev_eval)

    assert_module_frozen(encoder.module)
    if compute_module_weights_sha256(encoder.module) != encoder_hash_before:
        raise RuntimeError(
            f"[{cfg.name}] Frozen encoder weights changed after GT-box dev eval"
        )

    _log_progress(
        f"[{cfg.name}] Passed reload (0.0), resume ({max_step_loss_diff:.2e}/{max_resumed_param_diff:.2e}), "
        f"neg_retention={negative_pair_retention_audit['steps_on_negative_only_pairs']} neg steps, "
        f"GT dev diagnostic macro_ap50={gt_dev_eval['macro_ap50']:.4f}"
    )

    return {
        "config": cfg,
        "contract": contract,
        "param_count": param_count,
        "head": reloaded_head,
        "init_state": init_state,
        "final_state": final_state,
        "step_logs": step_logs,
        "step_log_payload": step_log_payload,
        "fit_ledger": fit_ledger,
        "negative_pair_retention_audit": negative_pair_retention_audit,
        "reload_parity": {
            "reload_parity_passed": True,
            "max_abs_param_diff": reload_param_diff,
            "max_abs_probe_diff": reload_probe_diff,
            "mutated_contract_rejected": mutated_rejected,
        },
        "resume_parity": {
            "resume_parity_passed": True,
            "resume_check_step": resume_check_step,
            "max_abs_step_loss_diff": max_step_loss_diff,
            "max_abs_final_param_diff": max_resumed_param_diff,
        },
        "gt_dev_eval": gt_dev_eval,
        "gt_dev_probs": gt_dev_probs,
        "gt_dev_scores": gt_dev_scores,
        "artifacts": {
            f"{cfg.name}__config": cfg_json_path,
            f"{cfg.name}__step_log": step_log_path,
            f"{cfg.name}__checkpoint_mid": mid_ckpt_path,
            f"{cfg.name}__checkpoint_final": final_ckpt_path,
            f"{cfg.name}__gt_dev_eval": gt_dev_eval_path,
        },
    }


def _run_quarantined_historical_compat_diagnostic(
    *,
    historical_ckpt_path,
    repo_root: Path,
    out_dir: Path,
    subset: dict,
    split_data: dict,
    dev_bundle: dict,
    candidate_cache: dict,
    text_feats: dict,
    gt_embedding_cache: dict,
    det_embedding_cache: dict,
    encoder,
    encoder_hash_before: str,
    prompts_fp: str,
    torch_device,
    resolved_device: str,
    coco_cls=None,
    cocoeval_cls=None,
) -> tuple[dict, dict]:
    """Run an explicitly opted-in, quarantined historical checkpoint compatibility check.

    CRITICAL: Historical FiLM/Outputs/film_final.pth predates grouped_split_seed42.json
    and may have trained on dev images. It is NEVER a clean dev baseline and is NEVER
    compared against fit-only smoke heads as a baseline.
    """
    from .checkpoints import (
        CHECKPOINT_FORMAT,
        load_checkpoint,
        migrate_legacy_state_dict,
    )
    from .encoders import assert_module_frozen, compute_module_weights_sha256
    from .models import build_head
    import torch

    src_path = Path(historical_ckpt_path)
    if not src_path.is_absolute() and not src_path.is_file():
        src_path = (repo_root / src_path).resolve()
    if not src_path.is_file():
        raise FileNotFoundError(
            f"Historical compatibility checkpoint not found: {src_path}"
        )

    legacy_cfg = load_config(repo_root / DEFAULT_LEGACY_FILM_CONFIG)
    declared_contract = config_to_contract(
        legacy_cfg,
        encoder_weights_sha256=encoder_hash_before,
        dataset_fingerprint=split_data["dataset_fingerprint"],
        task_prompts_fingerprint=prompts_fp,
    )

    quarantine_dir = out_dir / "quarantined_historical_compat"
    quarantine_dir.mkdir(parents=True, exist_ok=True)
    src_sha256 = sha256_file(src_path)

    raw_payload = torch.load(src_path, map_location="cpu", weights_only=True)
    is_structured = (
        isinstance(raw_payload, Mapping)
        and raw_payload.get("format") == CHECKPOINT_FORMAT
    )

    artifacts = {}
    head = build_head(legacy_cfg).to(torch_device)
    if is_structured:
        load_checkpoint(
            src_path, head, declared_contract, map_location=resolved_device
        )
        migrated_path = None
        load_mode = "structured_taskbench_checkpoint_v1"
    else:
        migrated_path = quarantine_dir / "migrated_historical_compat.pt"
        migrate_legacy_state_dict(
            src_path,
            migrated_path,
            declared_contract,
            extra={
                "clean_dev_baseline": False,
                "potential_dev_leakage_pre_grouped_split": True,
                "compatibility_diagnostic_only": True,
            },
        )
        load_checkpoint(
            migrated_path, head, declared_contract, map_location=resolved_device
        )
        artifacts["quarantined_historical_migrated_ckpt"] = migrated_path
        load_mode = "non_destructive_migrated_legacy_raw_state_dict"

    det_payloads, _ = _score_detector_cache_with_head(
        head=head,
        cfg=legacy_cfg,
        dev_bundle=dev_bundle,
        candidate_cache=candidate_cache,
        text_feats=text_feats,
        det_embedding_cache=det_embedding_cache,
        torch_device=torch_device,
    )
    det_eval = evaluate_detector_box_all_tasks(
        det_payloads,
        coco_cls=coco_cls,
        cocoeval_cls=cocoeval_cls,
        diagnostic_smoke_only=True,
    )

    gt_payloads, _, _ = _score_gt_dev_samples(
        head=head,
        cfg=legacy_cfg,
        dev_samples=dev_bundle["samples"],
        raw_tasks_subset=dev_bundle["raw_tasks_subset"],
        text_feats=text_feats,
        embedding_cache=gt_embedding_cache,
        torch_device=torch_device,
    )
    gt_eval = evaluate_all_tasks(
        gt_payloads,
        coco_cls=coco_cls,
        cocoeval_cls=cocoeval_cls,
    )

    assert_module_frozen(encoder.module)
    if compute_module_weights_sha256(encoder.module) != encoder_hash_before:
        raise RuntimeError(
            "Frozen encoder weights changed during quarantined historical compatibility check"
        )

    payload = to_json_native(
        {
            "clean_dev_baseline": False,
            "potential_dev_leakage_pre_grouped_split": True,
            "compatibility_diagnostic_only": True,
            "diagnostic_smoke_only": True,
            "contains_diagnostic_model_metrics": True,
            "contains_benchmark_results": False,
            "contains_official_test_results": False,
            "official_test_evaluated": False,
            "warning": (
                "QUARANTINED HISTORICAL COMPATIBILITY DIAGNOSTIC ONLY. "
                "Historical checkpoint predates grouped_split_seed42.json and may have "
                "trained on dev images. NEVER use as a clean dev baseline or compare "
                "against fit-only smoke heads."
            ),
            "source_checkpoint_path": str(src_path),
            "source_checkpoint_sha256": src_sha256,
            "source_checkpoint_unmodified_verified": sha256_file(src_path) == src_sha256,
            "load_mode": load_mode,
            "declared_config_name": legacy_cfg.name,
            "smoke_subset_fingerprint": subset["smoke_subset_fingerprint"],
            "candidate_cache_fingerprint": candidate_cache["cache_fingerprint"],
            "detector_dev_eval": det_eval,
            "gt_dev_eval": gt_eval,
        }
    )
    diag_path = _write_strict_json(
        out_dir / "historical_compatibility_diagnostic.json", payload
    )
    artifacts["historical_compatibility_diagnostic"] = diag_path

    summary_block = to_json_native(
        {
            "enabled": True,
            "clean_dev_baseline": False,
            "potential_dev_leakage_pre_grouped_split": True,
            "compatibility_diagnostic_only": True,
            "diagnostic_smoke_only": True,
            "official_test_evaluated": False,
            "warning": payload["warning"],
            "source_checkpoint_path": str(src_path),
            "source_checkpoint_sha256": src_sha256,
            "load_mode": load_mode,
            "detector_dev_macro_ap50_quarantined": det_eval["macro_ap50"],
            "gt_dev_macro_ap50_quarantined": gt_eval["macro_ap50"],
        }
    )
    return summary_block, artifacts


def run_stage2_smoke_pipeline(
    *,
    annotations_dir,
    train_images_dir,
    split_path,
    subset_path,
    output_dir,
    configs=DEFAULT_STAGE2_CONFIGS,
    encoder=None,
    detector=None,
    candidate_cache_path=None,
    expected_subset_fingerprint: str | None = None,
    max_steps: int = 100,
    resume_check_step: int = 50,
    device=None,
    runtime_dir=None,
    detector_weights_dir=None,
    detector_weights_name: str = "yolov8n.pt",
    detector_weights_path=None,
    detector_conf_thresh: float = 0.2,
    detector_weights_sha256: str | None = None,
    expected_detector_weights_sha256: str | None = None,
    expected_ultralytics_version: str | None = None,
    historical_compat_checkpoint=None,
    coco_cls=None,
    cocoeval_cls=None,
    repo_root=".",
) -> dict:
    """Run the complete bounded Stage-2 multi-config & YOLOv8n detector-dev smoke pipeline."""
    import torch

    from .encoders import (
        FrozenOpenCLIPEncoder,
        assert_module_frozen,
        compute_module_weights_sha256,
    )

    root_path = Path(repo_root).resolve()
    resolved_configs = _resolve_configs(configs, root_path)

    if (
        detector_weights_sha256 is not None
        and expected_detector_weights_sha256 is not None
        and detector_weights_sha256.strip().lower()
        != expected_detector_weights_sha256.strip().lower()
    ):
        raise ValueError(
            "Conflicting detector_weights_sha256 and expected_detector_weights_sha256 values"
        )
    resolved_expected_weights_sha256 = (
        detector_weights_sha256
        if detector_weights_sha256 is not None
        else expected_detector_weights_sha256
    )

    if max_steps < 2:
        raise ValueError(f"max_steps must be >= 2, got {max_steps}")
    if not (1 <= resume_check_step < max_steps):
        raise ValueError(
            f"resume_check_step must be in [1, max_steps-1], got {resume_check_step} "
            f"(max_steps={max_steps})"
        )

    if device is None:
        resolved_device = "cuda:0" if torch.cuda.is_available() else "cpu"
    else:
        resolved_device = str(device)
    if resolved_device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"Requested CUDA device '{resolved_device}' is not available")
    torch_device = torch.device(resolved_device)

    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Explicit writable runtime & detector weight directories (NEVER under repo_root or read-only cwd).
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
    ultralytics_config_dir = (resolved_runtime_dir / "ultralytics_config").resolve()
    for writable_dir in (
        resolved_runtime_dir,
        resolved_weights_dir,
        ultralytics_config_dir,
    ):
        writable_dir.mkdir(parents=True, exist_ok=True)
        if not os.access(writable_dir, os.W_OK):
            raise PermissionError(
                f"Configured Stage-2 runtime directory is not writable: {writable_dir}"
            )
    for env_key in ("YOLO_CONFIG_DIR", "ULTRALYTICS_CONFIG_DIR"):
        cur_val = os.environ.get(env_key, "").strip()
        if not cur_val or not os.access(cur_val, os.W_OK):
            os.environ[env_key] = str(ultralytics_config_dir)

    # 1. Verify grouped split & saved smoke subset (train-only; official test excluded)
    split_data = load_verified_grouped_split(split_path)
    subset = load_verified_smoke_subset(
        subset_path,
        split_data,
        expected_fingerprint=expected_subset_fingerprint,
    )
    _log_progress(
        f"Verified split ({split_data['split_fingerprint'][:12]}) and saved smoke subset "
        f"({subset['smoke_subset_fingerprint'][:12]}): fit={len(subset['fit_image_ids'])}, "
        f"dev={len(subset['dev_image_ids'])}, official_test=DISABLED"
    )

    # 2. Export stage2_env_manifest.json
    stage2_env_manifest_path = out_dir / "stage2_env_manifest.json"
    stage2_env_manifest = build_run_manifest(
        stage="smoke_stage2_env",
        config=[c.to_dict() for c in resolved_configs],
        seed=resolved_configs[0].seed,
        dataset_fingerprint=split_data["dataset_fingerprint"],
        split_fingerprint=split_data["split_fingerprint"],
        repo_root=root_path,
        extra={
            "device": resolved_device,
            "runtime_dir": str(resolved_runtime_dir),
            "detector_weights_dir": str(resolved_weights_dir),
            "ultralytics_config_dir": str(ultralytics_config_dir),
            "expected_ultralytics_version": expected_ultralytics_version,
            "diagnostic_smoke_only": True,
            "contains_diagnostic_model_metrics": True,
            "contains_benchmark_results": False,
            "contains_official_test_results": False,
            "official_test_evaluated": False,
            "smoke_subset_fingerprint": subset["smoke_subset_fingerprint"],
            "config_names": [c.name for c in resolved_configs],
            "historical_compat_checkpoint_enabled": bool(historical_compat_checkpoint),
        },
    )
    write_run_manifest(stage2_env_manifest_path, stage2_env_manifest)

    # 3. Build superset fit samples (retain_negative_pairs=True) + dev samples for shared GT crop cache
    fit_superset_bundle = build_smoke_samples(
        annotations_dir,
        train_images_dir,
        subset["fit_image_ids"],
        split_role="fit",
        retain_negative_pairs=True,
    )
    dev_bundle = build_smoke_samples(
        annotations_dir,
        train_images_dir,
        subset["dev_image_ids"],
        split_role="dev",
        retain_negative_pairs=True,
    )

    # 4. Initialize/verify ONE shared frozen encoder across all configs and detector candidate crops
    ref_cfg = resolved_configs[0]
    if encoder is None:
        _log_progress(
            f"Loading ONE shared frozen encoder {ref_cfg.encoder_model} "
            f"({ref_cfg.encoder_pretrained}) on {resolved_device}"
        )
        encoder = FrozenOpenCLIPEncoder(
            model_name=ref_cfg.encoder_model,
            pretrained=ref_cfg.encoder_pretrained,
            device=resolved_device,
            expected_dim=ref_cfg.feature_dim,
        )
    assert_module_frozen(encoder.module)
    encoder_hash_before = compute_module_weights_sha256(encoder.module)
    prompts_fp = task_prompts_fingerprint(TASK_PROMPTS)

    _log_progress("Encoding 14 task prompts and caching shared GT crop embeddings once")
    with torch.no_grad():
        raw_text_feats = encoder.encode_text_prompts(TASK_PROMPTS)
    text_feats = {
        int(k): v.detach().to(dtype=torch.float32, device="cpu")
        for k, v in raw_text_feats.items()
    }
    gt_embedding_cache, gt_extra_skipped = _cache_crop_embeddings(
        fit_superset_bundle["samples"] + dev_bundle["samples"], encoder
    )
    assert_module_frozen(encoder.module)
    if compute_module_weights_sha256(encoder.module) != encoder_hash_before:
        raise RuntimeError("Frozen encoder weights mutated during GT crop encoding")
    _log_progress(
        f"Cached {len(gt_embedding_cache)} unique GT crop embeddings; frozen encoder hash verified"
    )

    # 5. Train & verify every fit-only config head sequentially sharing the ONE frozen encoder
    all_artifacts: dict[str, Path] = {
        "stage2_env_manifest": stage2_env_manifest_path,
    }
    config_results: dict[str, dict] = {}
    for cfg in resolved_configs:
        res = _train_and_verify_single_config(
            cfg=cfg,
            annotations_dir=annotations_dir,
            train_images_dir=train_images_dir,
            subset=subset,
            split_data=split_data,
            dev_bundle=dev_bundle,
            text_feats=text_feats,
            gt_embedding_cache=gt_embedding_cache,
            encoder=encoder,
            encoder_hash_before=encoder_hash_before,
            prompts_fp=prompts_fp,
            max_steps=max_steps,
            resume_check_step=resume_check_step,
            torch_device=torch_device,
            resolved_device=resolved_device,
            cfg_out_dir=out_dir / "configs" / cfg.name,
            coco_cls=coco_cls,
            cocoeval_cls=cocoeval_cls,
        )
        config_results[cfg.name] = res
        all_artifacts.update(res["artifacts"])

    # 6. Verify B vs C GT-confidence equivalence (det_scores == 1.0)
    bc_gt_equivalence = None
    if (
        "variant_b_s1_film_retain_neg" in config_results
        and "variant_c_s1_film_ext_conf" in config_results
    ):
        bc_gt_equivalence = verify_bc_gt_equivalence(
            config_results["variant_b_s1_film_retain_neg"],
            config_results["variant_c_s1_film_ext_conf"],
            dev_samples=dev_bundle["samples"],
            raw_tasks_subset=dev_bundle["raw_tasks_subset"],
            text_feats=text_feats,
            gt_embedding_cache=gt_embedding_cache,
            torch_device=torch_device,
        )
        _log_progress(
            "B vs C GT-confidence equivalence PASSED: "
            f"init_diff={bc_gt_equivalence['max_abs_init_param_diff']:.1e}, "
            f"step_loss_diff={bc_gt_equivalence['max_abs_step_loss_diff']:.2e}, "
            f"gt_score_diff={bc_gt_equivalence['max_abs_gt_dev_score_diff']:.2e}, "
            f"mean_param_diff={bc_gt_equivalence['mean_abs_final_param_diff']:.2e}, "
            f"max_param_diff={bc_gt_equivalence['max_abs_final_param_diff']:.2e}"
        )

    # 7. Build or verify ONE common YOLOv8n candidate cache restricted strictly to the smoke-dev images
    dev_count = len(subset["dev_image_ids"])
    cache_out_path = out_dir / "smoke_dev_yolov8n_cache.json"
    if candidate_cache_path is not None:
        _log_progress(f"Loading and verifying existing candidate cache: {candidate_cache_path}")
        candidate_cache = load_candidate_cache(
            candidate_cache_path,
            expected_smoke_subset=subset,
            expected_split_data=split_data,
            expected_dev_count=dev_count,
            max_allowed_images=dev_count,
        )
        save_candidate_cache(candidate_cache, cache_out_path)
    else:
        if detector is None:
            det_cfg = DetectorConfig(
                detector_id="yolov8n",
                weights_name=detector_weights_name,
                conf=detector_conf_thresh,
                device=resolved_device,
                expected_weights_sha256=resolved_expected_weights_sha256,
                expected_ultralytics_version=expected_ultralytics_version,
            )
            _log_progress(
                f"Initializing pinned YOLOv8n detector ({det_cfg.weights_name}, "
                f"conf={det_cfg.conf}, device={resolved_device}, "
                f"weights_dir={resolved_weights_dir})"
            )
            detector = YOLOv8nDetectorAdapter(
                det_cfg,
                weights_path=detector_weights_path,
                weights_dir=resolved_weights_dir,
                runtime_dir=resolved_runtime_dir,
            )
        else:
            det_meta = detector.metadata()
            if expected_ultralytics_version is not None:
                actual_ver = det_meta.get("ultralytics_version")
                if actual_ver != expected_ultralytics_version:
                    raise ValueError(
                        f"Injected detector ultralytics_version mismatch: "
                        f"expected {expected_ultralytics_version!r}, found {actual_ver!r}"
                    )
            if resolved_expected_weights_sha256 is not None:
                actual_sha = str(det_meta.get("weights_sha256", "")).lower()
                if actual_sha != resolved_expected_weights_sha256.strip().lower():
                    raise ValueError(
                        f"Injected detector weights_sha256 mismatch: "
                        f"expected {resolved_expected_weights_sha256!r}, found {actual_sha!r}"
                    )
        _log_progress(
            f"Building common detector candidate cache strictly for {dev_count} smoke-dev images"
        )
        candidate_cache = build_smoke_dev_candidate_cache(
            smoke_subset=subset,
            split_data=split_data,
            annotations_dir=annotations_dir,
            train_images_dir=train_images_dir,
            detector=detector,
            expected_dev_count=dev_count,
            max_allowed_images=dev_count,
        )
        save_candidate_cache(candidate_cache, cache_out_path)

    # Reload & verify saved candidate cache from disk to confirm roundtrip integrity.
    candidate_cache = load_candidate_cache(
        cache_out_path,
        expected_smoke_subset=subset,
        expected_split_data=split_data,
        expected_dev_count=dev_count,
        max_allowed_images=dev_count,
    )
    all_artifacts["smoke_dev_yolov8n_cache"] = cache_out_path
    _log_progress(
        f"Verified common candidate cache ({candidate_cache['cache_fingerprint'][:12]}): "
        f"images={candidate_cache['num_images']}, "
        f"total_candidates={candidate_cache['summary']['total_candidates']}, "
        f"empty_images={candidate_cache['summary']['num_empty_candidate_images']}"
    )

    # 8. Pre-encode unique detector candidate crops ONCE with the SAME frozen encoder
    _log_progress("Encoding unique detector candidate crops once with frozen encoder")
    det_embedding_cache, det_unique_crops = _cache_detector_candidate_embeddings(
        candidate_cache, train_images_dir, encoder
    )
    assert_module_frozen(encoder.module)
    if compute_module_weights_sha256(encoder.module) != encoder_hash_before:
        raise RuntimeError("Frozen encoder weights mutated during detector crop encoding")
    _log_progress(
        f"Cached {det_unique_crops} unique detector crop embeddings; frozen encoder hash verified"
    )

    # 9. Score the shared candidate cache with every fit-only head & run shared detector-box evaluator
    for cfg in resolved_configs:
        res = config_results[cfg.name]
        det_payloads, det_outputs = _score_detector_cache_with_head(
            head=res["head"],
            cfg=cfg,
            dev_bundle=dev_bundle,
            candidate_cache=candidate_cache,
            text_feats=text_feats,
            det_embedding_cache=det_embedding_cache,
            torch_device=torch_device,
        )
        det_eval_raw = evaluate_detector_box_all_tasks(
            det_payloads,
            coco_cls=coco_cls,
            cocoeval_cls=cocoeval_cls,
            diagnostic_smoke_only=True,
        )
        det_dev_eval = to_json_native(
            {
                "config_name": cfg.name,
                "head_id": cfg.head_id,
                "diagnostic_smoke_only": True,
                "contains_diagnostic_model_metrics": True,
                "contains_benchmark_results": False,
                "contains_official_test_results": False,
                "official_test_evaluated": False,
                "warning": (
                    "Bounded Stage-2 smoke-dev YOLOv8n detector-box diagnostic evaluation only. "
                    "NOT a benchmark performance result and NOT comparable to official test AP50."
                ),
                "smoke_subset_fingerprint": subset["smoke_subset_fingerprint"],
                "dataset_fingerprint": split_data["dataset_fingerprint"],
                "split_fingerprint": split_data["split_fingerprint"],
                "candidate_cache_fingerprint": candidate_cache["cache_fingerprint"],
                **det_eval_raw,
            }
        )
        det_eval_path = _write_strict_json(
            out_dir / "configs" / cfg.name / "detector_dev_eval.json", det_dev_eval
        )
        res["detector_dev_eval"] = det_dev_eval
        res["detector_dev_outputs"] = det_outputs
        res["artifacts"][f"{cfg.name}__detector_dev_eval"] = det_eval_path
        all_artifacts[f"{cfg.name}__detector_dev_eval"] = det_eval_path
        _log_progress(
            f"[{cfg.name}] Detector-box dev diagnostic eval: "
            f"macro_ap50={det_dev_eval['macro_ap50']:.4f}, "
            f"top1_pos={det_dev_eval['pooled_selection']['top1_success_positive']}, "
            f"cond_sel={det_dev_eval['pooled_selection']['conditional_selection_accuracy']}, "
            f"neg_fsr={det_dev_eval['pooled_selection']['negative_false_selection_rate']}"
        )

    # 10. Verify B vs C non-unit detector confidence divergence (confs < 1.0)
    bc_detector_divergence = None
    if (
        "variant_b_s1_film_retain_neg" in config_results
        and "variant_c_s1_film_ext_conf" in config_results
    ):
        bc_detector_divergence = verify_bc_detector_divergence(
            config_results["variant_b_s1_film_retain_neg"],
            config_results["variant_c_s1_film_ext_conf"],
            dev_bundle=dev_bundle,
            candidate_cache=candidate_cache,
            text_feats=text_feats,
            det_embedding_cache=det_embedding_cache,
            torch_device=torch_device,
        )
        _log_progress(
            "B vs C detector confidence divergence PASSED: "
            f"non_unit_cands={bc_detector_divergence['num_non_unit_conf_candidates']}, "
            f"max_score_diff={bc_detector_divergence['max_abs_detector_score_diff']:.6f}, "
            f"identical_weights_max_score_diff="
            f"{bc_detector_divergence['identical_weights_max_abs_detector_score_diff']:.6f}"
        )

    # 11. Run Oracle Selection Diagnostics on the EXACT same 32-image candidate cache
    oracle_task_payloads = {}
    for task_id in TASK_NUMBERS:
        raw_task = dev_bundle["raw_tasks_subset"][task_id]
        expected_ids = [im["id"] for im in raw_task["images"]]
        oracle_task_payloads[task_id] = {
            "raw_task_data": raw_task,
            "processed_image_ids": expected_ids,
            "candidates_by_image": {
                img_id: candidate_cache["images"][str(img_id)]["candidates"]
                for img_id in expected_ids
            },
        }
    oracle_eval_raw = evaluate_oracle_selection_all_tasks(
        oracle_task_payloads,
        threshold=0.5,
        coco_cls=coco_cls,
        cocoeval_cls=cocoeval_cls,
        diagnostic_smoke_only=True,
    )
    oracle_ps = oracle_eval_raw["pooled_selection"]
    if oracle_ps["candidate_available_pairs"] > 0:
        if abs(float(oracle_ps["conditional_selection_accuracy"]) - 1.0) > 1e-12:
            raise RuntimeError(
                "Oracle invariant violated: conditional_selection_accuracy != 1.0 "
                f"(got {oracle_ps['conditional_selection_accuracy']})"
            )
    if oracle_ps["negative_pairs"] > 0:
        if float(oracle_ps["negative_false_selection_rate"]) != 0.0:
            raise RuntimeError(
                "Oracle invariant violated: negative_false_selection_rate != 0.0 "
                f"(got {oracle_ps['negative_false_selection_rate']})"
            )
    if oracle_ps["positive_pairs"] > 0:
        if (
            abs(
                float(oracle_ps["top1_success_positive"])
                - float(oracle_ps["preferred_proposal_image_recall"])
            )
            > 1e-12
        ):
            raise RuntimeError(
                "Oracle invariant violated: top1_success_positive != preferred_proposal_image_recall"
            )

    oracle_detector_dev_eval = to_json_native(
        {
            "diagnostic_smoke_only": True,
            "contains_diagnostic_model_metrics": True,
            "contains_benchmark_results": False,
            "contains_official_test_results": False,
            "official_test_evaluated": False,
            "warning": (
                "Bounded Stage-2 smoke-dev YOLOv8n oracle-selection diagnostic upper bound only. "
                "NOT a benchmark performance result and NOT comparable to official test AP50."
            ),
            "smoke_subset_fingerprint": subset["smoke_subset_fingerprint"],
            "dataset_fingerprint": split_data["dataset_fingerprint"],
            "split_fingerprint": split_data["split_fingerprint"],
            "candidate_cache_fingerprint": candidate_cache["cache_fingerprint"],
            **oracle_eval_raw,
        }
    )
    oracle_eval_path = _write_strict_json(
        out_dir / "oracle_detector_dev_eval.json", oracle_detector_dev_eval
    )
    all_artifacts["oracle_detector_dev_eval"] = oracle_eval_path
    _log_progress(
        "Oracle selection diagnostic PASSED: "
        f"macro_ap50={oracle_detector_dev_eval['macro_ap50']:.4f}, "
        f"proposal_recall={oracle_ps['preferred_proposal_image_recall']}, "
        f"oracle_inst_recall={oracle_ps['oracle_preferred_instance_recall']}, "
        f"cond_sel={oracle_ps['conditional_selection_accuracy']}, "
        f"neg_fsr={oracle_ps['negative_false_selection_rate']}"
    )

    # 12. Optional quarantined historical compatibility check (OFF by default)
    historical_compat_block = None
    if historical_compat_checkpoint is not None:
        _log_progress(
            "Running EXPLICITLY OPTED-IN QUARANTINED historical compatibility diagnostic "
            "(clean_dev_baseline=False, potential_dev_leakage_pre_grouped_split=True)"
        )
        historical_compat_block, hist_artifacts = (
            _run_quarantined_historical_compat_diagnostic(
                historical_ckpt_path=historical_compat_checkpoint,
                repo_root=root_path,
                out_dir=out_dir,
                subset=subset,
                split_data=split_data,
                dev_bundle=dev_bundle,
                candidate_cache=candidate_cache,
                text_feats=text_feats,
                gt_embedding_cache=gt_embedding_cache,
                det_embedding_cache=det_embedding_cache,
                encoder=encoder,
                encoder_hash_before=encoder_hash_before,
                prompts_fp=prompts_fp,
                torch_device=torch_device,
                resolved_device=resolved_device,
                coco_cls=coco_cls,
                cocoeval_cls=cocoeval_cls,
            )
        )
        all_artifacts.update(hist_artifacts)

    # 13. Final frozen-encoder immutability verification
    encoder_hash_after = compute_module_weights_sha256(encoder.module)
    assert_module_frozen(encoder.module)
    if encoder_hash_after != encoder_hash_before:
        raise RuntimeError(
            f"Frozen encoder weights mutated during Stage-2 pipeline: "
            f"{encoder_hash_before} != {encoder_hash_after}"
        )

    # 14. Build & write stage2_matrix_summary.json (strictly separating controlled fit-only heads)
    controlled_fit_only_configs = {}
    for cfg in resolved_configs:
        res = config_results[cfg.name]
        gt_ev = res["gt_dev_eval"]
        det_ev = res["detector_dev_eval"]
        controlled_fit_only_configs[cfg.name] = {
            "config_name": cfg.name,
            "variant_kind": cfg.variant_kind,
            "head_id": cfg.head_id,
            "param_count": res["param_count"],
            "score_semantics": cfg.score_semantics,
            "internal_confidence": cfg.internal_confidence,
            "external_confidence": cfg.external_confidence,
            "loss_type": cfg.loss_type,
            "retain_negative_pairs": cfg.retain_negative_pairs,
            "clean_fit_only_smoke_head": True,
            "training": {
                "max_steps": max_steps,
                "resume_check_step": resume_check_step,
                "all_losses_finite": res["step_log_payload"]["all_losses_finite"],
                "all_grads_finite": res["step_log_payload"]["all_grads_finite"],
                "first_loss": res["step_log_payload"]["first_loss"],
                "final_loss": res["step_log_payload"]["final_loss"],
                "max_param_delta_from_init": res["step_log_payload"][
                    "max_param_delta_from_init"
                ],
            },
            "negative_pair_retention_audit": res["negative_pair_retention_audit"],
            "reload_parity": res["reload_parity"],
            "resume_parity": res["resume_parity"],
            "gt_dev_eval_summary": {
                "eval_mode": gt_ev["eval_mode"],
                "macro_ap50": gt_ev["macro_ap50"],
                "macro_ap_coco": gt_ev["macro_ap_coco"],
                "total_task_image_pairs": gt_ev["coverage"]["total_task_image_pairs"],
                "unique_processed_images": gt_ev["coverage"]["unique_processed_images"],
                "top1_success_positive": gt_ev["pooled_selection"][
                    "top1_success_positive"
                ],
                "negative_false_selection_rate": gt_ev["pooled_selection"][
                    "negative_false_selection_rate"
                ],
            },
            "detector_dev_eval_summary": {
                "eval_mode": det_ev["eval_mode"],
                "macro_ap50": det_ev["macro_ap50"],
                "macro_ap_coco": det_ev["macro_ap_coco"],
                "oracle_minus_head_macro_ap50": float(
                    oracle_detector_dev_eval["macro_ap50"] - det_ev["macro_ap50"]
                ),
                "proposal_and_selection_summary": det_ev[
                    "proposal_and_selection_summary"
                ],
            },
        }

    crop_audit_ledger = {
        "fit_superset_skipped_degenerate_boxes_count": fit_superset_bundle["ledger"][
            "skipped_degenerate_boxes_count"
        ],
        "dev_gt_skipped_degenerate_boxes_count": dev_bundle["ledger"][
            "skipped_degenerate_boxes_count"
        ],
        "gt_encoding_extra_skipped_count": len(gt_extra_skipped),
        "detector_cache_skipped_degenerate_boxes_count": candidate_cache["summary"][
            "total_skipped_degenerate_boxes"
        ],
        "cached_unique_gt_crops": len(gt_embedding_cache),
        "cached_unique_detector_crops": det_unique_crops,
        "silent_whole_image_fallback_used": False,
    }

    matrix_summary = to_json_native(
        {
            "evidence_type": "bounded_stage2_multi_config_and_detector_smoke_diagnostic_only",
            "diagnostic_smoke_only": True,
            "contains_diagnostic_model_metrics": True,
            "contains_benchmark_results": False,
            "contains_official_test_results": False,
            "official_test_evaluated": False,
            "warning": (
                "Bounded Stage-2 multi-config & YOLOv8n smoke-dev diagnostic results only. "
                "NOT benchmark results and NOT comparable to official test AP50."
            ),
            "device": resolved_device,
            "runtime_dir": str(resolved_runtime_dir),
            "detector_weights_dir": str(resolved_weights_dir),
            "ultralytics_config_dir": str(ultralytics_config_dir),
            "dataset_fingerprint": split_data["dataset_fingerprint"],
            "split_fingerprint": split_data["split_fingerprint"],
            "smoke_subset_fingerprint": subset["smoke_subset_fingerprint"],
            "subset_counts": {
                "fit_unique_images": len(subset["fit_image_ids"]),
                "dev_unique_images": len(subset["dev_image_ids"]),
                "dev_total_task_image_pairs": dev_bundle["ledger"]["total_declared_pairs"],
                "dev_positive_pairs": dev_bundle["ledger"]["positive_pairs"],
                "dev_negative_only_pairs": dev_bundle["ledger"]["negative_only_pairs"],
                "dev_annotation_free_pairs": dev_bundle["ledger"]["annotation_free_pairs"],
            },
            "encoder": {
                "model_name": getattr(encoder, "model_name", ref_cfg.encoder_model),
                "pretrained": getattr(encoder, "pretrained", ref_cfg.encoder_pretrained),
                "feature_dim": getattr(encoder, "feature_dim", ref_cfg.feature_dim),
                "weights_sha256_before": encoder_hash_before,
                "weights_sha256_after": encoder_hash_after,
                "encoder_frozen_verified": True,
            },
            "detector_cache_summary": {
                "scope": candidate_cache["scope"],
                "cache_fingerprint": candidate_cache["cache_fingerprint"],
                "coco_category_mapping_fingerprint": candidate_cache[
                    "coco_category_mapping_fingerprint"
                ],
                "candidate_ordering_rule": candidate_cache["candidate_ordering_rule"],
                "detector": candidate_cache["detector"],
                "summary": candidate_cache["summary"],
            },
            "crop_audit_ledger": crop_audit_ledger,
            "controlled_fit_only_configs": controlled_fit_only_configs,
            "bc_gt_equivalence": bc_gt_equivalence,
            "bc_detector_divergence": bc_detector_divergence,
            "oracle_detector_dev_summary": {
                "eval_mode": oracle_detector_dev_eval["eval_mode"],
                "macro_ap50": oracle_detector_dev_eval["macro_ap50"],
                "macro_ap_coco": oracle_detector_dev_eval["macro_ap_coco"],
                "proposal_and_selection_summary": oracle_detector_dev_eval[
                    "proposal_and_selection_summary"
                ],
                "candidate_and_negative_audit_pooled": oracle_detector_dev_eval[
                    "candidate_and_negative_audit"
                ]["pooled"],
                "oracle_scoring_rule": oracle_detector_dev_eval["oracle_scoring_rule"],
            },
            "historical_compatibility_diagnostic": historical_compat_block,
        }
    )
    matrix_summary_path = _write_strict_json(
        out_dir / "stage2_matrix_summary.json", matrix_summary
    )
    all_artifacts["stage2_matrix_summary"] = matrix_summary_path

    # 15. Write stage2_run_manifest.json binding every artifact SHA256
    stage2_run_manifest_path = out_dir / "stage2_run_manifest.json"
    stage2_run_manifest = build_run_manifest(
        stage="gpu_smoke_stage2",
        config=[c.to_dict() for c in resolved_configs],
        seed=resolved_configs[0].seed,
        dataset_fingerprint=split_data["dataset_fingerprint"],
        split_fingerprint=split_data["split_fingerprint"],
        artifacts=all_artifacts,
        repo_root=root_path,
        extra={
            "diagnostic_smoke_only": True,
            "contains_diagnostic_model_metrics": True,
            "contains_benchmark_results": False,
            "contains_official_test_results": False,
            "official_test_evaluated": False,
            "device": resolved_device,
            "runtime_dir": str(resolved_runtime_dir),
            "detector_weights_dir": str(resolved_weights_dir),
            "ultralytics_config_dir": str(ultralytics_config_dir),
            "expected_ultralytics_version": expected_ultralytics_version,
            "smoke_subset_fingerprint": subset["smoke_subset_fingerprint"],
            "candidate_cache_fingerprint": candidate_cache["cache_fingerprint"],
            "encoder": matrix_summary["encoder"],
            "config_names": [c.name for c in resolved_configs],
            "bc_gt_equivalence_passed": (
                bc_gt_equivalence["bc_gt_equivalence_passed"]
                if bc_gt_equivalence is not None
                else None
            ),
            "bc_detector_divergence_observed": (
                bc_detector_divergence["bc_detector_divergence_observed"]
                if bc_detector_divergence is not None
                else None
            ),
            "oracle_detector_dev_macro_ap50_diagnostic_only": oracle_detector_dev_eval[
                "macro_ap50"
            ],
            "historical_compatibility_diagnostic_enabled": (
                historical_compat_block is not None
            ),
        },
    )
    write_run_manifest(stage2_run_manifest_path, stage2_run_manifest)
    _log_progress(
        f"Exported Stage-2 manifest & {len(all_artifacts)} artifacts to {out_dir}"
    )

    return {
        "output_dir": str(out_dir),
        "manifest_path": str(stage2_run_manifest_path),
        "manifest": stage2_run_manifest,
        "matrix_summary": matrix_summary,
        "candidate_cache": candidate_cache,
        "oracle_eval": oracle_detector_dev_eval,
        "historical_compatibility_diagnostic": historical_compat_block,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--configs",
        nargs="+",
        default=list(DEFAULT_STAGE2_CONFIGS),
        help="List of ExperimentConfig JSON paths (default: GGNN + Variant B + Variant C)",
    )
    ap.add_argument(
        "--annotations",
        required=True,
        help="Directory containing COCO-Tasks task_{1..14}_train.json files",
    )
    ap.add_argument(
        "--train-images",
        required=True,
        help="Directory containing COCO 2014 train2014 JPEG images",
    )
    ap.add_argument(
        "--split",
        default=DEFAULT_SAVED_SPLIT_PATH,
        help="Path to verified grouped_split_seed42.json",
    )
    ap.add_argument(
        "--subset",
        default=DEFAULT_SAVED_SUBSET_PATH,
        help="Path to saved manifests/gpu_smoke_685cb68/smoke_subset.json",
    )
    ap.add_argument(
        "--expected-subset-fingerprint",
        default=None,
        help="Optional exact SHA256 fingerprint to enforce on --subset",
    )
    ap.add_argument(
        "--output",
        required=True,
        help="Output directory for bounded Stage-2 smoke artifacts",
    )
    ap.add_argument("--max-steps", type=int, default=100)
    ap.add_argument("--resume-check-step", type=int, default=50)
    ap.add_argument("--device", default=None)
    ap.add_argument(
        "--runtime-dir",
        default=None,
        help="Writable runtime directory for caches/configs (default: <output>/runtime)",
    )
    ap.add_argument(
        "--detector-weights-dir",
        default=None,
        help="Writable directory for detector weights (default: <runtime-dir>/weights)",
    )
    ap.add_argument("--candidate-cache", default=None)
    ap.add_argument("--detector-weights-name", default="yolov8n.pt")
    ap.add_argument("--detector-weights-path", default=None)
    ap.add_argument("--detector-conf-thresh", type=float, default=0.2)
    ap.add_argument(
        "--detector-weights-sha256",
        "--expected-detector-weights-sha256",
        dest="detector_weights_sha256",
        default=None,
        help="Optional exact SHA256 pin for detector weights file",
    )
    ap.add_argument(
        "--expected-ultralytics-version",
        default=None,
        help="Optional exact installed ultralytics version string to enforce",
    )
    ap.add_argument(
        "--historical-compat-checkpoint",
        default=None,
        help=(
            "OPTIONAL QUARANTINED compatibility-only historical checkpoint path "
            "(NEVER a clean dev baseline; omitted by default)."
        ),
    )
    ap.add_argument("--repo-root", default=".")
    args = ap.parse_args()

    result = run_stage2_smoke_pipeline(
        annotations_dir=args.annotations,
        train_images_dir=args.train_images,
        split_path=args.split,
        subset_path=args.subset,
        output_dir=args.output,
        configs=args.configs,
        candidate_cache_path=args.candidate_cache,
        expected_subset_fingerprint=args.expected_subset_fingerprint,
        max_steps=args.max_steps,
        resume_check_step=args.resume_check_step,
        device=args.device,
        runtime_dir=args.runtime_dir,
        detector_weights_dir=args.detector_weights_dir,
        detector_weights_name=args.detector_weights_name,
        detector_weights_path=args.detector_weights_path,
        detector_conf_thresh=args.detector_conf_thresh,
        detector_weights_sha256=args.detector_weights_sha256,
        expected_ultralytics_version=args.expected_ultralytics_version,
        historical_compat_checkpoint=args.historical_compat_checkpoint,
        repo_root=args.repo_root,
    )
    extra = result["manifest"]["extra"]
    print(
        json.dumps(
            to_json_native(
                {
                    "status": "passed",
                    "output_dir": result["output_dir"],
                    "manifest_path": result["manifest_path"],
                    "official_test_evaluated": extra["official_test_evaluated"],
                    "diagnostic_smoke_only": extra["diagnostic_smoke_only"],
                    "contains_benchmark_results": extra["contains_benchmark_results"],
                    "encoder_frozen_verified": extra["encoder"]["encoder_frozen_verified"],
                    "bc_gt_equivalence_passed": extra["bc_gt_equivalence_passed"],
                    "bc_detector_divergence_observed": extra[
                        "bc_detector_divergence_observed"
                    ],
                    "candidate_cache_fingerprint": extra["candidate_cache_fingerprint"],
                    "oracle_detector_dev_macro_ap50_diagnostic_only": extra[
                        "oracle_detector_dev_macro_ap50_diagnostic_only"
                    ],
                }
            ),
            allow_nan=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()

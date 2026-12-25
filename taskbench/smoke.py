"""Bounded GPU/CPU smoke pipeline for the COCO-Tasks reproducibility foundation.

python -m taskbench.smoke --config configs/legacy_s1_film.json \
    --annotations PATH --train-images PATH --split PATH --output PATH

Hard boundaries:
- Official test set evaluation is DISABLED (never opens task_*_test.json).
- Pure standard-library at import time (lazy torch/PIL/numpy/open_clip imports).
- Never silently substitutes a whole-image (0, 0, W, H) crop for a degenerate box.
- Produces diagnostic smoke artifacts only (never benchmark performance claims).
"""

import argparse
from collections import Counter, defaultdict
from collections.abc import Mapping
import copy
import json
import math
from pathlib import Path
import random

from .config import (
    ExperimentConfig,
    TASK_NUMBERS,
    TASK_PROMPTS,
    config_to_contract,
    load_config,
    task_prompts_fingerprint,
)
from .evaluation import evaluate_all_tasks, to_json_native
from .manifest import build_run_manifest, write_run_manifest
from .validate_data import compute_split_fingerprint


def _log_progress(message: str) -> None:
    print(f"[smoke] {message}", flush=True)


def _write_strict_json(path: Path, payload) -> Path:
    normalized = to_json_native(payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(normalized, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return path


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


def _select_pool_subset(pool_ids, task_image_roles, target_count: int, seed: int) -> list:
    pool_set = set(pool_ids)
    if target_count <= 0:
        raise ValueError(f"target_count must be positive, got {target_count}")
    if target_count > len(pool_set):
        raise ValueError(
            f"requested {target_count} images, but pool only contains {len(pool_set)} unique images"
        )

    ordered = sorted(pool_set)
    rng = random.Random(seed)
    rng.shuffle(ordered)
    rank = {img_id: idx for idx, img_id in enumerate(ordered)}

    # Build coverage goals: positive & negative-only per task, plus >=1 annotation-free overall.
    goals_by_image = defaultdict(set)
    all_goals = set()
    has_any_ann_free = False

    for task_id in TASK_NUMBERS:
        roles = task_image_roles[task_id]
        pos_in_pool = roles["positive"] & pool_set
        neg_in_pool = roles["negative_only"] & pool_set
        free_in_pool = roles["annotation_free"] & pool_set
        if pos_in_pool:
            goal = (task_id, "positive")
            all_goals.add(goal)
            for img_id in pos_in_pool:
                goals_by_image[img_id].add(goal)
        if neg_in_pool:
            goal = (task_id, "negative_only")
            all_goals.add(goal)
            for img_id in neg_in_pool:
                goals_by_image[img_id].add(goal)
        if free_in_pool:
            has_any_ann_free = True
            for img_id in free_in_pool:
                goals_by_image[img_id].add(("any", "annotation_free"))
    if has_any_ann_free:
        all_goals.add(("any", "annotation_free"))

    selected = set()
    uncovered = set(all_goals)

    while len(selected) < target_count and uncovered:
        best_id = None
        best_gain = 0
        best_rank = None
        for img_id, img_goals in goals_by_image.items():
            if img_id in selected:
                continue
            gain = len(img_goals & uncovered)
            if gain <= 0:
                continue
            r = rank[img_id]
            if gain > best_gain or (gain == best_gain and (best_rank is None or r < best_rank)):
                best_id = img_id
                best_gain = gain
                best_rank = r
        if best_id is None:
            break
        selected.add(best_id)
        uncovered -= goals_by_image[best_id]

    for img_id in ordered:
        if len(selected) >= target_count:
            break
        if img_id not in selected:
            selected.add(img_id)

    return sorted(selected)


def select_smoke_subset(
    annotations_dir,
    fit_image_ids,
    dev_image_ids,
    *,
    target_fit_ids: int = 64,
    target_dev_ids: int = 32,
    seed: int = 42,
) -> dict:
    """Deterministically select coverage-first smoke fit/dev subsets strictly from train JSONs."""
    fit_pool = set(fit_image_ids)
    dev_pool = set(dev_image_ids)
    if fit_pool & dev_pool:
        raise ValueError("fit_image_ids and dev_image_ids must be disjoint")

    ann_root = Path(annotations_dir)
    task_image_roles = {}
    task_pos_counts = {}
    task_image_sets = {}

    for task_id in TASK_NUMBERS:
        p = ann_root / f"task_{task_id}_train.json"
        if not p.is_file():
            raise FileNotFoundError(f"Training annotation file not found: {p}")
        raw = json.loads(p.read_bytes())
        idset = {im["id"] for im in raw["images"]}
        pos = Counter()
        total = Counter()
        for ann in raw["annotations"]:
            img_id = ann["image_id"]
            total[img_id] += 1
            if ann["category_id"] == 1:
                pos[img_id] += 1
        task_image_sets[task_id] = idset
        task_pos_counts[task_id] = pos
        task_image_roles[task_id] = {
            "positive": {i for i in idset if pos[i] > 0},
            "negative_only": {i for i in idset if total[i] > 0 and pos[i] == 0},
            "annotation_free": {i for i in idset if total[i] == 0},
        }

    smoke_fit_ids = _select_pool_subset(fit_pool, task_image_roles, target_fit_ids, seed)
    smoke_dev_ids = _select_pool_subset(
        dev_pool, task_image_roles, target_dev_ids, seed + 100003
    )

    smoke_fit_set = set(smoke_fit_ids)
    smoke_dev_set = set(smoke_dev_ids)
    if not smoke_fit_set.issubset(fit_pool) or not smoke_dev_set.issubset(dev_pool):
        raise ValueError("smoke subset escaped source fit/dev pools")
    if smoke_fit_set & smoke_dev_set:
        raise ValueError("smoke fit and dev subsets are not disjoint")

    per_task = {}
    fit_tasks_pos = 0
    fit_tasks_neg = 0
    fit_total_free = 0
    dev_tasks_pos = 0
    dev_tasks_neg = 0
    dev_total_free = 0

    for task_id in TASK_NUMBERS:
        roles = task_image_roles[task_id]
        pos_counts = task_pos_counts[task_id]
        idset = task_image_sets[task_id]

        fit_active = idset & smoke_fit_set
        dev_active = idset & smoke_dev_set

        f_pos = len(fit_active & roles["positive"])
        f_neg = len(fit_active & roles["negative_only"])
        f_free = len(fit_active & roles["annotation_free"])
        f_pref = sum(pos_counts[i] for i in fit_active)

        d_pos = len(dev_active & roles["positive"])
        d_neg = len(dev_active & roles["negative_only"])
        d_free = len(dev_active & roles["annotation_free"])
        d_pref = sum(pos_counts[i] for i in dev_active)

        fit_tasks_pos += int(f_pos > 0)
        fit_tasks_neg += int(f_neg > 0)
        fit_total_free += f_free
        dev_tasks_pos += int(d_pos > 0)
        dev_tasks_neg += int(d_neg > 0)
        dev_total_free += d_free

        per_task[str(task_id)] = {
            "fit": len(fit_active),
            "fit_positive_pairs": f_pos,
            "fit_negative_only_pairs": f_neg,
            "fit_annotation_free_pairs": f_free,
            "fit_preferred_objects": f_pref,
            "dev": len(dev_active),
            "dev_positive_pairs": d_pos,
            "dev_negative_only_pairs": d_neg,
            "dev_annotation_free_pairs": d_free,
            "dev_preferred_objects": d_pref,
        }

    return {
        "seed": seed,
        "target_fit_ids": target_fit_ids,
        "target_dev_ids": target_dev_ids,
        "official_test_excluded": True,
        "smoke_subset_fingerprint": compute_split_fingerprint(
            smoke_fit_ids, smoke_dev_ids
        ),
        "fit_image_ids": smoke_fit_ids,
        "dev_image_ids": smoke_dev_ids,
        "per_task": per_task,
        "coverage_summary": {
            "fit_unique_images": len(smoke_fit_ids),
            "dev_unique_images": len(smoke_dev_ids),
            "fit_tasks_with_positive": fit_tasks_pos,
            "fit_tasks_with_negative_only": fit_tasks_neg,
            "fit_total_annotation_free_pairs": fit_total_free,
            "dev_tasks_with_positive": dev_tasks_pos,
            "dev_tasks_with_negative_only": dev_tasks_neg,
            "dev_total_annotation_free_pairs": dev_total_free,
        },
    }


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


def build_smoke_samples(
    annotations_dir,
    images_dir,
    selected_image_ids,
    *,
    split_role: str,
    retain_negative_pairs: bool,
) -> dict:
    """Build deterministic fit/dev smoke samples strictly from task_{1..14}_train.json."""
    if split_role not in ("fit", "dev"):
        raise ValueError(
            f"split_role must be 'fit' or 'dev' (official 'test' is disabled), got {split_role!r}"
        )
    if not isinstance(retain_negative_pairs, bool):
        raise ValueError("retain_negative_pairs must be a bool")

    from PIL import Image

    ann_root = Path(annotations_dir)
    images_root = Path(images_dir).resolve()
    if not images_root.is_dir():
        raise FileNotFoundError(f"Images directory not found: {images_root}")

    selected_set = set(selected_image_ids)
    image_size_cache = {}
    samples = []
    raw_tasks_subset = {}

    ledger = {
        "total_declared_pairs": 0,
        "retained_pairs": 0,
        "positive_pairs": 0,
        "negative_only_pairs": 0,
        "dropped_negative_only_pairs": 0,
        "annotation_free_pairs": 0,
        "skipped_annotation_free_pairs": 0,
        "dropped_all_degenerate_pairs": 0,
        "skipped_degenerate_boxes": [],
    }

    for task_id in TASK_NUMBERS:
        p = ann_root / f"task_{task_id}_train.json"
        if not p.is_file():
            raise FileNotFoundError(f"Training annotation file not found: {p}")
        raw = json.loads(p.read_bytes())

        selected_images = sorted(
            (im for im in raw["images"] if im["id"] in selected_set),
            key=lambda im: im["id"],
        )
        selected_task_ids = {im["id"] for im in selected_images}

        anns_by_image = defaultdict(list)
        subset_anns = []
        for ann in raw["annotations"]:
            if ann["image_id"] in selected_task_ids:
                anns_by_image[ann["image_id"]].append(ann)
                subset_anns.append(ann)

        raw_tasks_subset[task_id] = {
            "info": raw.get("info", {}),
            "images": [dict(im) for im in selected_images],
            "annotations": [dict(a) for a in subset_anns],
        }

        for im in selected_images:
            img_id = im["id"]
            img_path = (images_root / im["file_name"]).resolve()
            if not img_path.is_relative_to(images_root):
                raise ValueError(f"Image path escapes images_dir: {im['file_name']}")
            if not img_path.is_file():
                raise FileNotFoundError(
                    f"Referenced image missing on disk (task={task_id}, image_id={img_id}): {img_path}"
                )
            if img_path not in image_size_cache:
                with Image.open(img_path) as probe_img:
                    image_size_cache[img_path] = probe_img.size
            img_w, img_h = image_size_cache[img_path]

            img_anns = sorted(anns_by_image[img_id], key=lambda a: a["id"])
            has_pos = any(a["category_id"] == 1 for a in img_anns)
            is_ann_free = len(img_anns) == 0
            is_neg_only = (not is_ann_free) and (not has_pos)

            ledger["total_declared_pairs"] += 1
            ledger["positive_pairs"] += int(has_pos)
            ledger["negative_only_pairs"] += int(is_neg_only)
            ledger["annotation_free_pairs"] += int(is_ann_free)

            if split_role == "fit":
                if is_ann_free:
                    ledger["skipped_annotation_free_pairs"] += 1
                    continue
                if is_neg_only and not retain_negative_pairs:
                    ledger["dropped_negative_only_pairs"] += 1
                    continue

            valid_anns = []
            for ann in img_anns:
                cat_id = ann["category_id"]
                if isinstance(cat_id, bool) or cat_id not in (0, 1):
                    raise ValueError(
                        f"Invalid category_id {cat_id!r} in task={task_id}, ann={ann.get('id')}"
                    )
                (x, y, w, h), (x1, y1, x2, y2), is_deg, reason = _clamp_box_xywh(
                    ann["bbox"], img_w, img_h
                )
                if is_deg:
                    skip_rec = {
                        "task_id": task_id,
                        "image_id": img_id,
                        "annotation_id": ann["id"],
                        "category_id": int(cat_id),
                        "bbox": [x, y, w, h],
                        "image_size": [img_w, img_h],
                        "clamped_xyxy": [x1, y1, x2, y2],
                        "reason": reason,
                    }
                    if cat_id == 1:
                        raise ValueError(
                            f"Degenerate preferred bbox (will NOT substitute whole image): {skip_rec}"
                        )
                    ledger["skipped_degenerate_boxes"].append(skip_rec)
                    continue
                valid_anns.append(
                    {
                        "id": ann["id"],
                        "bbox": [x, y, w, h],
                        "category_id": int(cat_id),
                        "area": ann.get("area", w * h),
                        "iscrowd": int(ann.get("iscrowd", 0)),
                    }
                )

            if split_role == "fit" and len(valid_anns) == 0:
                ledger["dropped_all_degenerate_pairs"] += 1
                continue

            pair_type = (
                "positive"
                if has_pos
                else ("annotation_free" if is_ann_free else "negative_only")
            )
            samples.append(
                {
                    "task_id": task_id,
                    "image_id": img_id,
                    "image_path": str(img_path),
                    "file_name": im["file_name"],
                    "pair_type": pair_type,
                    "annotations": valid_anns,
                }
            )
            ledger["retained_pairs"] += 1

    ledger["skipped_degenerate_boxes_count"] = len(ledger["skipped_degenerate_boxes"])
    return {
        "split_role": split_role,
        "retain_negative_pairs": retain_negative_pairs,
        "samples": samples,
        "raw_tasks_subset": raw_tasks_subset,
        "ledger": ledger,
    }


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


def _cache_crop_embeddings(samples_list, encoder, *, batch_size: int = 64):
    """Pre-encode all unique GT crops once with the frozen encoder."""
    from PIL import Image
    import torch

    by_image = defaultdict(dict)
    for sample in samples_list:
        img_path = sample["image_path"]
        for ann in sample["annotations"]:
            box_key = tuple(ann["bbox"])
            if box_key not in by_image[img_path]:
                by_image[img_path][box_key] = {
                    "category_id": ann["category_id"],
                    "task_id": sample["task_id"],
                    "image_id": sample["image_id"],
                    "annotation_id": ann["id"],
                }

    embedding_cache = {}
    extra_skipped = []

    for img_path in sorted(by_image.keys()):
        box_meta_map = by_image[img_path]
        ordered_keys = sorted(box_meta_map.keys())
        crops = []
        valid_keys = []
        with Image.open(img_path) as img:
            rgb_img = img.convert("RGB")
            for box_key in ordered_keys:
                meta = box_meta_map[box_key]
                crop, skip_rec = crop_box_xywh(
                    rgb_img,
                    box_key,
                    category_id=meta["category_id"],
                    task_id=meta["task_id"],
                    image_id=meta["image_id"],
                    annotation_id=meta["annotation_id"],
                )
                if skip_rec is not None:
                    extra_skipped.append(skip_rec)
                    continue
                crops.append(crop)
                valid_keys.append(box_key)

        if not crops:
            continue

        with torch.no_grad():
            for start in range(0, len(crops), batch_size):
                batch_crops = crops[start : start + batch_size]
                batch_keys = valid_keys[start : start + batch_size]
                feats = encoder.encode_crops(batch_crops).detach().to(
                    dtype=torch.float32, device="cpu"
                )
                if not torch.isfinite(feats).all():
                    raise RuntimeError(
                        f"Frozen encoder produced non-finite embeddings for {img_path}"
                    )
                for key, vec in zip(batch_keys, feats):
                    embedding_cache[(img_path, key)] = vec

    return embedding_cache, extra_skipped


def _get_sample_for_cursor(fit_samples, cursor: int, seed: int):
    num_samples = len(fit_samples)
    epoch = cursor // num_samples
    idx_in_epoch = cursor % num_samples
    perm = list(range(num_samples))
    random.Random(seed + epoch).shuffle(perm)
    return epoch, fit_samples[perm[idx_in_epoch]]


def _run_training_steps(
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
            raise RuntimeError(f"Non-finite training loss at step {step}: {loss.item()}")

        optimizer.zero_grad(set_to_none=True)
        loss.backward()

        grad_sq_sum = 0.0
        for name, param in head.named_parameters():
            if not param.requires_grad:
                continue
            if param.grad is None:
                raise RuntimeError(f"Missing gradient for parameter '{name}' at step {step}")
            if not torch.isfinite(param.grad).all():
                raise RuntimeError(
                    f"Non-finite gradient for parameter '{name}' at step {step}"
                )
            grad_sq_sum += float(param.grad.detach().pow(2).sum().item())

        from .encoders import assert_module_frozen

        assert_module_frozen(encoder.module)
        optimizer.step()

        record = {
            "step": step,
            "epoch": epoch,
            "sample_cursor": cursor,
            "task_id": sample["task_id"],
            "image_id": sample["image_id"],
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


def _max_state_dict_diff(state_a, state_b) -> float:
    import torch

    if set(state_a.keys()) != set(state_b.keys()):
        raise ValueError("state_dict keys do not match")
    max_diff = 0.0
    for key in state_a:
        diff = float(
            torch.max(
                torch.abs(state_a[key].detach().cpu().float() - state_b[key].detach().cpu().float())
            ).item()
        )
        if diff > max_diff:
            max_diff = diff
    return max_diff


def run_smoke_pipeline(
    *,
    config,
    annotations_dir,
    train_images_dir,
    split_path,
    output_dir,
    encoder=None,
    target_fit_ids: int = 64,
    target_dev_ids: int = 32,
    max_steps: int = 100,
    resume_check_step: int = 50,
    device=None,
    coco_cls=None,
    cocoeval_cls=None,
    repo_root=".",
) -> dict:
    """Run the complete bounded GPU/CPU smoke pipeline (official test disabled)."""
    import torch
    import torch.nn as nn

    from .checkpoints import (
        capture_rng_state,
        load_checkpoint,
        restore_rng_state,
        save_checkpoint,
    )
    from .encoders import (
        FrozenOpenCLIPEncoder,
        assert_module_frozen,
        compute_module_weights_sha256,
    )
    from .models import build_head, score_candidates

    cfg = config if isinstance(config, ExperimentConfig) else load_config(config)
    cfg.validate()

    if max_steps < 2:
        raise ValueError(f"max_steps must be >= 2, got {max_steps}")
    if not (1 <= resume_check_step < max_steps):
        raise ValueError(
            f"resume_check_step must be in [1, max_steps-1], got {resume_check_step} (max_steps={max_steps})"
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

    _set_deterministic_seeds(cfg.seed)

    # 1. Export smoke_config.json and smoke_env_manifest.json
    _log_progress(
        f"Starting bounded smoke pipeline (config={cfg.name}, device={resolved_device}, "
        f"max_steps={max_steps}, resume_check_step={resume_check_step}, official_test=DISABLED)"
    )
    smoke_config_path = _write_strict_json(out_dir / "smoke_config.json", cfg.to_dict())
    smoke_env_manifest_path = out_dir / "smoke_env_manifest.json"
    smoke_env_manifest = build_run_manifest(
        stage="smoke_env",
        config=cfg,
        seed=cfg.seed,
        repo_root=repo_root,
        extra={
            "device": resolved_device,
            "diagnostic_smoke_only": True,
            "official_test_evaluated": False,
        },
    )
    write_run_manifest(smoke_env_manifest_path, smoke_env_manifest)

    # 2. Load verified grouped split & build deterministic smoke subset (train-only)
    split_data = load_verified_grouped_split(split_path)
    subset = select_smoke_subset(
        annotations_dir,
        split_data["fit_image_ids"],
        split_data["dev_image_ids"],
        target_fit_ids=target_fit_ids,
        target_dev_ids=target_dev_ids,
        seed=cfg.seed,
    )
    smoke_subset_path = _write_strict_json(out_dir / "smoke_subset.json", subset)
    _log_progress(
        f"Loaded verified split & selected subset: fit={len(subset['fit_image_ids'])}, "
        f"dev={len(subset['dev_image_ids'])}, subset_fp={subset['smoke_subset_fingerprint'][:12]}"
    )

    # 3. Build fit and dev samples strictly from task_{1..14}_train.json
    fit_bundle = build_smoke_samples(
        annotations_dir,
        train_images_dir,
        subset["fit_image_ids"],
        split_role="fit",
        retain_negative_pairs=cfg.retain_negative_pairs,
    )
    dev_bundle = build_smoke_samples(
        annotations_dir,
        train_images_dir,
        subset["dev_image_ids"],
        split_role="dev",
        retain_negative_pairs=True,
    )
    fit_samples = fit_bundle["samples"]
    dev_samples = dev_bundle["samples"]
    if not fit_samples:
        raise ValueError("No fit samples retained for smoke training")
    _log_progress(
        f"Built samples: fit_retained={len(fit_samples)} "
        f"(dropped_neg={fit_bundle['ledger']['dropped_negative_only_pairs']}, "
        f"skipped_ann_free={fit_bundle['ledger']['skipped_annotation_free_pairs']}), "
        f"dev_retained={len(dev_samples)}"
    )

    # 4. Initialize/verify frozen encoder and build checkpoint contract
    if encoder is None:
        _log_progress(
            f"Loading frozen encoder {cfg.encoder_model} ({cfg.encoder_pretrained}) on {resolved_device}"
        )
        encoder = FrozenOpenCLIPEncoder(
            model_name=cfg.encoder_model,
            pretrained=cfg.encoder_pretrained,
            device=resolved_device,
            expected_dim=cfg.feature_dim,
        )
    assert_module_frozen(encoder.module)
    encoder_hash_before = compute_module_weights_sha256(encoder.module)

    prompts_fp = task_prompts_fingerprint(TASK_PROMPTS)
    contract = config_to_contract(
        cfg,
        encoder_weights_sha256=encoder_hash_before,
        dataset_fingerprint=split_data["dataset_fingerprint"],
        task_prompts_fingerprint=prompts_fp,
    )

    # 5. Pre-encode 14 task prompts and all unique GT crops once with frozen encoder
    _log_progress("Encoding 14 task prompts and caching GT crop embeddings with frozen encoder")
    with torch.no_grad():
        raw_text_feats = encoder.encode_text_prompts(TASK_PROMPTS)
    text_feats = {
        int(k): v.detach().to(dtype=torch.float32, device="cpu")
        for k, v in raw_text_feats.items()
    }
    embedding_cache, extra_skipped = _cache_crop_embeddings(
        fit_samples + dev_samples, encoder
    )
    assert_module_frozen(encoder.module)
    if compute_module_weights_sha256(encoder.module) != encoder_hash_before:
        raise RuntimeError("Frozen encoder weights mutated during feature encoding")
    _log_progress(
        f"Cached {len(embedding_cache)} unique crop embeddings; frozen encoder hash verified"
    )

    crop_audit_ledger = {
        "fit_skipped_degenerate_boxes": fit_bundle["ledger"]["skipped_degenerate_boxes"],
        "dev_skipped_degenerate_boxes": dev_bundle["ledger"]["skipped_degenerate_boxes"],
        "encoding_skipped_degenerate_boxes": extra_skipped,
        "total_skipped_degenerate_boxes": (
            len(fit_bundle["ledger"]["skipped_degenerate_boxes"])
            + len(dev_bundle["ledger"]["skipped_degenerate_boxes"])
            + len(extra_skipped)
        ),
        "silent_whole_image_fallback_used": False,
    }

    # 6. Uninterrupted bounded smoke training (1..max_steps)
    _set_deterministic_seeds(cfg.seed)
    head = build_head(cfg).to(torch_device)
    init_state = copy.deepcopy(head.state_dict())
    optimizer = torch.optim.Adam(head.parameters(), lr=cfg.lr)
    criterion = (
        nn.BCELoss() if cfg.loss_type == "bce" else nn.BCEWithLogitsLoss()
    )

    mid_ckpt_path = out_dir / f"smoke_checkpoint_step{resume_check_step}.pt"
    final_ckpt_path = out_dir / "smoke_checkpoint_final.pt"

    def _on_step(step, epoch, cursor, record):
        if step in (1, resume_check_step, max_steps) or (step % 25 == 0):
            _log_progress(
                f"Step {step}/{max_steps}: loss={record['loss']:.6f}, "
                f"grad_norm={record['grad_norm']:.6f}, task={record['task_id']}"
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
                extra={"smoke_subset_fingerprint": subset["smoke_subset_fingerprint"]},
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
                extra={"smoke_subset_fingerprint": subset["smoke_subset_fingerprint"]},
            )

    step_logs, _ = _run_training_steps(
        head=head,
        optimizer=optimizer,
        criterion=criterion,
        config=cfg,
        fit_samples=fit_samples,
        text_feats=text_feats,
        embedding_cache=embedding_cache,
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
            f"Frozen encoder weights changed during training: {encoder_hash_before} != {encoder_hash_after}"
        )

    final_state = copy.deepcopy(head.state_dict())
    max_param_delta_from_init = _max_state_dict_diff(init_state, final_state)
    if max_param_delta_from_init <= 0.0:
        raise RuntimeError("Smoke training produced zero parameter updates")

    losses = [entry["loss"] for entry in step_logs]
    step_log_payload = {
        "max_steps": max_steps,
        "resume_check_step": resume_check_step,
        "all_losses_finite": all(math.isfinite(x) for x in losses),
        "all_grads_finite": all(math.isfinite(e["grad_norm"]) for e in step_logs),
        "first_loss": losses[0],
        "final_loss": losses[-1],
        "min_loss": min(losses),
        "max_loss": max(losses),
        "max_param_delta_from_init": max_param_delta_from_init,
        "steps": step_logs,
    }
    smoke_step_log_path = _write_strict_json(
        out_dir / "smoke_step_log.json", step_log_payload
    )

    # 7. Checkpoint reload & contract-mismatch verification
    _log_progress("Verifying checkpoint reload parity and contract-drift rejection")
    reloaded_head = build_head(cfg).to(torch_device)
    load_checkpoint(
        final_ckpt_path, reloaded_head, contract, map_location=resolved_device
    )
    reload_param_diff = _max_state_dict_diff(final_state, reloaded_head.state_dict())
    if reload_param_diff != 0.0:
        raise RuntimeError(
            f"Reloaded checkpoint parameters differ from trained head: max_abs_diff={reload_param_diff}"
        )

    probe_sample = next((s for s in dev_samples if s["annotations"]), fit_samples[0])
    probe_img_feats = torch.stack(
        [
            embedding_cache[(probe_sample["image_path"], tuple(a["bbox"]))]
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
            f"Reloaded checkpoint forward probe differs: max_abs_diff={reload_probe_diff}"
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
        raise RuntimeError("Mutated checkpoint contract was NOT rejected by load_checkpoint")
    _log_progress(
        f"Reload parity PASSED (param_diff={reload_param_diff}, probe_diff={reload_probe_diff}, "
        "mutated_contract_rejected=True)"
    )

    # 8. Interrupted / resumed training parity verification (resume_check_step -> max_steps)
    _log_progress(
        f"Verifying interrupt/resume parity (step {resume_check_step} -> {max_steps})"
    )
    resumed_head = build_head(cfg).to(torch_device)
    resumed_opt = torch.optim.Adam(resumed_head.parameters(), lr=cfg.lr)
    ckpt_mid = load_checkpoint(
        mid_ckpt_path, resumed_head, contract, map_location=resolved_device
    )
    resumed_opt.load_state_dict(ckpt_mid["optimizer_state_dict"])
    restore_rng_state(ckpt_mid["rng_state"])
    resumed_logs, _ = _run_training_steps(
        head=resumed_head,
        optimizer=resumed_opt,
        criterion=criterion,
        config=cfg,
        fit_samples=fit_samples,
        text_feats=text_feats,
        embedding_cache=embedding_cache,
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
            "Interrupted/resumed training parity failed: "
            f"max_abs_step_loss_diff={max_step_loss_diff}, "
            f"max_abs_final_param_diff={max_resumed_param_diff}"
        )
    _log_progress(
        f"Resume parity PASSED (max_step_loss_diff={max_step_loss_diff:.2e}, "
        f"max_param_diff={max_resumed_param_diff:.2e})"
    )

    # 9. Dev-only diagnostic evaluation via shared taskbench.evaluation.evaluate_all_tasks
    _log_progress("Running dev-only GT-box diagnostic evaluation across all 14 tasks")
    dev_by_task = defaultdict(list)
    for sample in dev_samples:
        dev_by_task[sample["task_id"]].append(sample)

    task_payloads = {}
    reloaded_head.eval()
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
                _, _, final_scores = score_candidates(
                    reloaded_head, cfg, img_feats, task_text, det_scores
                )
                for ann, score_val in zip(anns, final_scores.detach().cpu().tolist()):
                    detections.append(
                        {
                            "image_id": sample["image_id"],
                            "category_id": 1,
                            "bbox": list(ann["bbox"]),
                            "score": float(score_val),
                        }
                    )
            task_payloads[task_id] = {
                "raw_task_data": dev_bundle["raw_tasks_subset"][task_id],
                "detections": detections,
                "processed_image_ids": processed_ids,
            }

    eval_result = evaluate_all_tasks(
        task_payloads,
        coco_cls=coco_cls,
        cocoeval_cls=cocoeval_cls,
    )
    smoke_dev_eval = to_json_native(
        {
            "diagnostic_smoke_only": True,
            "eval_mode": "smoke_dev_gt_boxes_diagnostic_only",
            "official_test_evaluated": False,
            "warning": (
                "Bounded smoke-dev GT-box diagnostic evaluation only. "
                "NOT a benchmark performance result and NOT comparable to official test AP50."
            ),
            "smoke_subset_fingerprint": subset["smoke_subset_fingerprint"],
            "dataset_fingerprint": split_data["dataset_fingerprint"],
            "split_fingerprint": split_data["split_fingerprint"],
            **eval_result,
        }
    )
    smoke_dev_eval_path = _write_strict_json(
        out_dir / "smoke_dev_eval.json", smoke_dev_eval
    )
    _log_progress(
        f"Dev-only diagnostic eval completed (macro_ap50={eval_result['macro_ap50']:.4f}, "
        f"all_complete={eval_result['coverage']['all_complete']})"
    )

    # 10. Write final smoke_run_manifest.json binding all artifacts & checks
    smoke_run_manifest_path = out_dir / "smoke_run_manifest.json"
    smoke_run_manifest = build_run_manifest(
        stage="gpu_smoke",
        config=cfg,
        seed=cfg.seed,
        dataset_fingerprint=split_data["dataset_fingerprint"],
        split_fingerprint=split_data["split_fingerprint"],
        artifacts={
            "smoke_config": smoke_config_path,
            "smoke_env_manifest": smoke_env_manifest_path,
            "smoke_subset": smoke_subset_path,
            "smoke_step_log": smoke_step_log_path,
            "smoke_checkpoint_mid": mid_ckpt_path,
            "smoke_checkpoint_final": final_ckpt_path,
            "smoke_dev_eval": smoke_dev_eval_path,
        },
        repo_root=repo_root,
        extra={
            "diagnostic_smoke_only": True,
            "official_test_evaluated": False,
            "device": resolved_device,
            "smoke_subset_fingerprint": subset["smoke_subset_fingerprint"],
            "encoder": {
                "model_name": getattr(encoder, "model_name", cfg.encoder_model),
                "pretrained": getattr(encoder, "pretrained", cfg.encoder_pretrained),
                "feature_dim": getattr(encoder, "feature_dim", cfg.feature_dim),
                "weights_sha256_before": encoder_hash_before,
                "weights_sha256_after": encoder_hash_after,
                "encoder_frozen_verified": True,
            },
            "training": {
                "max_steps": max_steps,
                "resume_check_step": resume_check_step,
                "all_losses_finite": step_log_payload["all_losses_finite"],
                "all_grads_finite": step_log_payload["all_grads_finite"],
                "first_loss": step_log_payload["first_loss"],
                "final_loss": step_log_payload["final_loss"],
                "max_param_delta_from_init": max_param_delta_from_init,
            },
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
            "sample_ledgers": {
                "fit": fit_bundle["ledger"],
                "dev": dev_bundle["ledger"],
            },
            "crop_audit_ledger": crop_audit_ledger,
            "smoke_dev_eval_summary": {
                "eval_mode": smoke_dev_eval["eval_mode"],
                "macro_ap50": eval_result["macro_ap50"],
                "macro_ap_coco": eval_result["macro_ap_coco"],
                "coverage_all_complete": eval_result["coverage"]["all_complete"],
            },
        },
    )
    write_run_manifest(smoke_run_manifest_path, smoke_run_manifest)
    _log_progress(f"Exported all 8 smoke artifacts & manifest to {out_dir}")

    return {
        "output_dir": str(out_dir),
        "manifest_path": str(smoke_run_manifest_path),
        "manifest": smoke_run_manifest,
        "subset": subset,
        "dev_eval": smoke_dev_eval,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--config",
        default="configs/legacy_s1_film.json",
        help="Path to ExperimentConfig JSON",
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
        required=True,
        help="Path to verified grouped_split_seed42.json",
    )
    ap.add_argument(
        "--output",
        required=True,
        help="Output directory for bounded smoke artifacts",
    )
    ap.add_argument("--fit-ids", type=int, default=64)
    ap.add_argument("--dev-ids", type=int, default=32)
    ap.add_argument("--max-steps", type=int, default=100)
    ap.add_argument("--resume-check-step", type=int, default=50)
    ap.add_argument("--device", default=None)
    ap.add_argument("--repo-root", default=".")
    args = ap.parse_args()

    result = run_smoke_pipeline(
        config=args.config,
        annotations_dir=args.annotations,
        train_images_dir=args.train_images,
        split_path=args.split,
        output_dir=args.output,
        target_fit_ids=args.fit_ids,
        target_dev_ids=args.dev_ids,
        max_steps=args.max_steps,
        resume_check_step=args.resume_check_step,
        device=args.device,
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
                    "encoder_frozen_verified": extra["encoder"]["encoder_frozen_verified"],
                    "reload_parity_passed": extra["reload_parity"]["reload_parity_passed"],
                    "resume_parity_passed": extra["resume_parity"]["resume_parity_passed"],
                    "smoke_dev_macro_ap50_diagnostic_only": extra["smoke_dev_eval_summary"][
                        "macro_ap50"
                    ],
                }
            ),
            allow_nan=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()

"""Validate all 28 annotation files and build a train-only image-grouped split.

python -m taskbench.validate_data --annotations PATH --output report.json
Optional: --train-images PATH --test-images PATH --decode --release-manifest PATH
          --split-output PATH
No model packages or network access are required. JSON-only reports do not
establish image availability, decoded integrity, or completeness versus COCO.
"""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random

from .protocol import checked_box


class _ValidationReport(dict):
    """JSON-serializable report dict carrying non-serialized train image stats."""

    def __init__(self, *args, train_image_stats=None, **kwargs):
        super().__init__(*args, **kwargs)
        self._train_image_stats = train_image_stats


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
    vals = []
    for v in coords:
        if isinstance(v, bool):
            raise ValueError("bbox coordinate must be a finite number, not bool")
        fv = float(v)
        if not math.isfinite(fv):
            raise ValueError("bbox coordinate must be finite")
        vals.append(fv)
    x, y, w, h = vals
    if w < 0.0 or h < 0.0:
        raise ValueError("bbox width and height must be non-negative")
    return x, y, w, h


def grouped_split(ids, seed=42, fraction=0.2):
    """Deterministically partition unique image IDs into disjoint fit and dev lists."""
    if isinstance(fraction, bool) or not isinstance(fraction, (int, float)):
        raise ValueError("development fraction must be in (0,1)")
    if not math.isfinite(fraction) or not 0 < fraction < 1:
        raise ValueError("development fraction must be in (0,1)")
    ordered = sorted(set(ids))
    random.Random(seed).shuffle(ordered)
    n = round(len(ordered) * fraction)
    if n == 0 or n == len(ordered):
        raise ValueError("insufficient unique images for requested split")
    dev = sorted(ordered[:n])
    fit = sorted(ordered[n:])
    return fit, dev


def compute_split_fingerprint(fit_image_ids, dev_image_ids):
    """Compute a deterministic SHA256 over canonical fit and dev image ID lists."""
    payload = {
        "fit_image_ids": sorted(fit_image_ids),
        "dev_image_ids": sorted(dev_image_ids),
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _load_train_image_stats_from_dir(annotations):
    """Load compact per-task train image classification stats from annotation JSONs."""
    stats_by_task = {}
    ann_root = Path(annotations)
    for task in range(1, 15):
        p = ann_root / f"task_{task}_train.json"
        d = json.loads(p.read_bytes())
        idset = {im["id"] for im in d["images"]}
        pos = Counter()
        total = Counter()
        for a in d["annotations"]:
            total[a["image_id"]] += 1
            pos[a["image_id"]] += int(a["category_id"] == 1)
        stats_by_task[task] = {
            "positive_counts": {img_id: pos[img_id] for img_id in idset if pos[img_id] > 0},
            "negative_only_ids": {
                img_id for img_id in idset if total[img_id] > 0 and pos[img_id] == 0
            },
            "annotation_free_ids": {img_id for img_id in idset if total[img_id] == 0},
        }
    return stats_by_task


def _subset_task_stats(task_ids, subset_ids, task_stats):
    """Compute positive/negative-only/annotation-free/preferred-object counts on a subset."""
    active = task_ids & subset_ids
    pos_counts = task_stats["positive_counts"]
    neg_only = task_stats["negative_only_ids"]
    ann_free = task_stats["annotation_free_ids"]

    pos_pairs = 0
    pref_objs = 0
    for img_id in active:
        cnt = pos_counts.get(img_id, 0)
        if cnt > 0:
            pos_pairs += 1
            pref_objs += cnt

    neg_pairs = len(active & neg_only)
    free_pairs = len(active & ann_free)
    if pos_pairs + neg_pairs + free_pairs != len(active):
        raise ValueError("per-task image partition counts do not sum to subset size")

    return {
        "total": len(active),
        "positive_pairs": pos_pairs,
        "negative_only_pairs": neg_pairs,
        "annotation_free_pairs": free_pairs,
        "preferred_objects": pref_objs,
    }


def build_development_split(
    report,
    seed=42,
    fraction=0.2,
    *,
    annotations=None,
    train_image_stats=None,
):
    """Build a train-only grouped fit/dev split from a passed validation report."""
    if report.get("status") != "passed":
        raise ValueError("cannot build development split from failed validation report")
    train_ids = {
        i for r in report["tasks"] if r["split"] == "train" for i in r["image_ids"]
    }
    test_ids = {
        i for r in report["tasks"] if r["split"] == "test" for i in r["image_ids"]
    }
    fit, dev = grouped_split(train_ids, seed=seed, fraction=fraction)
    fit_set = set(fit)
    dev_set = set(dev)
    if fit_set & dev_set:
        raise ValueError("fit and dev splits must be strictly disjoint")
    if (fit_set | dev_set) & test_ids:
        raise ValueError("development split must not overlap official test image IDs")
    if (fit_set | dev_set) != train_ids:
        raise ValueError("development split must partition official train image IDs")

    resolved_stats = train_image_stats
    if resolved_stats is None:
        resolved_stats = getattr(report, "_train_image_stats", None)
    if resolved_stats is None and annotations is not None:
        resolved_stats = _load_train_image_stats_from_dir(annotations)

    split_fingerprint = compute_split_fingerprint(fit, dev)
    per_task = {}
    for r in report["tasks"]:
        if r["split"] != "train":
            continue
        task_id = r["task"]
        task_img_set = set(r["image_ids"])
        fit_count = len(task_img_set & fit_set)
        dev_count = len(task_img_set & dev_set)
        entry = {
            "fit": fit_count,
            "dev": dev_count,
        }
        if resolved_stats is not None and task_id in resolved_stats:
            tstats = resolved_stats[task_id]
            fit_cov = _subset_task_stats(task_img_set, fit_set, tstats)
            dev_cov = _subset_task_stats(task_img_set, dev_set, tstats)
            entry.update(
                {
                    "fit_positive_pairs": fit_cov["positive_pairs"],
                    "fit_negative_only_pairs": fit_cov["negative_only_pairs"],
                    "fit_annotation_free_pairs": fit_cov["annotation_free_pairs"],
                    "fit_preferred_objects": fit_cov["preferred_objects"],
                    "dev_positive_pairs": dev_cov["positive_pairs"],
                    "dev_negative_only_pairs": dev_cov["negative_only_pairs"],
                    "dev_annotation_free_pairs": dev_cov["annotation_free_pairs"],
                    "dev_preferred_objects": dev_cov["preferred_objects"],
                }
            )
        per_task[str(task_id)] = entry

    return {
        "seed": seed,
        "fraction": fraction,
        "split_fingerprint": split_fingerprint,
        "train_only_policy": {
            "drawn_from": "official_train_only",
            "official_test_excluded": True,
            "fit_dev_disjoint": True,
            "test_overlap_count": 0,
        },
        "fit_image_ids": fit,
        "dev_image_ids": dev,
        "per_task": per_task,
    }


def validate(
    annotations,
    train_images=None,
    test_images=None,
    decode=False,
    release_manifest=None,
):
    """Validate all 28 COCO-Tasks annotation files and optional image roots."""
    rows, errors, ids_by_split, digests = [], [], {"train": set(), "test": set()}, {}
    train_image_stats = {}
    if decode and (train_images is None or test_images is None):
        raise ValueError("--decode requires both image roots")
    verified_paths = {}
    for split, expected_count in [("train", 3600), ("test", 900)]:
        root = train_images if split == "train" else test_images
        for task in range(1, 15):
            p = Path(annotations) / f"task_{task}_{split}.json"
            row = dict(
                task=task,
                split=split,
                images=0,
                annotations=0,
                positive_pairs=0,
                negative_only_pairs=0,
                annotation_free_pairs=0,
                preferred_objects=0,
                nonpreferred_objects=0,
                degenerate_nonpreferred_boxes=0,
                degenerate_nonpreferred_annotation_ids=[],
                missing_images=0,
                corrupt_images=0,
                preferred_per_image={},
                image_ids=[],
            )
            rows.append(row)
            try:
                raw = p.read_bytes()
                if raw.startswith(b"version https://git-lfs"):
                    raise ValueError(
                        "Git-LFS pointer; annotation payload not downloaded"
                    )
                d = json.loads(raw)
                digests[p.name] = hashlib.sha256(raw).hexdigest()
                if release_manifest is not None:
                    expected = release_manifest["files"][p.name]
                    if (
                        len(raw) != expected["size"]
                        or digests[p.name] != expected["sha256"]
                    ):
                        raise ValueError(
                            "annotation payload does not match pinned release"
                        )
                images = d["images"]
                anns = d["annotations"]
                image_ids = [im["id"] for im in images]
                if len(set(image_ids)) != len(images):
                    raise ValueError("duplicate image IDs")
                if len(images) != expected_count:
                    raise ValueError(
                        f"expected {expected_count} images, found {len(images)}"
                    )
                if len({a["id"] for a in anns}) != len(anns):
                    raise ValueError("duplicate annotation IDs")
                idset = set(image_ids)
                pos = Counter()
                total = Counter()
                degenerate_nonpreferred_ids = []
                for a in anns:
                    cat_id = a["category_id"]
                    if (
                        a["image_id"] not in idset
                        or isinstance(cat_id, bool)
                        or cat_id not in (0, 1)
                    ):
                        raise ValueError(
                            "orphan annotation or invalid preferred label"
                        )
                    if cat_id == 1:
                        checked_box(a["bbox"])
                    else:
                        _, _, bw, bh = _checked_nonnegative_box(a["bbox"])
                        if bw == 0.0 or bh == 0.0:
                            degenerate_nonpreferred_ids.append(a["id"])
                    if "COCO_category_id" not in a:
                        raise ValueError("missing original COCO category")
                    total[a["image_id"]] += 1
                    pos[a["image_id"]] += int(cat_id == 1)
                if split == "train":
                    train_image_stats[task] = {
                        "positive_counts": {
                            img_id: pos[img_id] for img_id in idset if pos[img_id] > 0
                        },
                        "negative_only_ids": {
                            img_id
                            for img_id in idset
                            if total[img_id] > 0 and pos[img_id] == 0
                        },
                        "annotation_free_ids": {
                            img_id for img_id in idset if total[img_id] == 0
                        },
                    }
                row.update(
                    images=len(images),
                    annotations=len(anns),
                    image_ids=sorted(idset),
                    positive_pairs=sum(pos[i] > 0 for i in idset),
                    negative_only_pairs=sum(
                        total[i] > 0 and pos[i] == 0 for i in idset
                    ),
                    annotation_free_pairs=sum(total[i] == 0 for i in idset),
                    preferred_objects=sum(pos.values()),
                    nonpreferred_objects=len(anns) - sum(pos.values()),
                    degenerate_nonpreferred_boxes=len(degenerate_nonpreferred_ids),
                    degenerate_nonpreferred_annotation_ids=sorted(
                        degenerate_nonpreferred_ids
                    )[:50],
                    preferred_per_image=dict(
                        sorted(Counter(pos[i] for i in idset).items())
                    ),
                )
                ids_by_split[split].update(idset)
                if root is not None:
                    root_path = Path(root).resolve()
                    for im in images:
                        ip = (root_path / im["file_name"]).resolve()
                        if not ip.is_relative_to(root_path):
                            raise ValueError("image path escapes image root")
                        if ip not in verified_paths:
                            state = "ok"
                            if not ip.is_file():
                                state = "missing"
                            elif decode:
                                from PIL import Image

                                try:
                                    with Image.open(ip) as img:
                                        img.load()
                                        if img.size != (im["width"], im["height"]):
                                            raise ValueError(
                                                "image dimensions mismatch"
                                            )
                                except (OSError, ValueError):
                                    state = "corrupt"
                            verified_paths[ip] = state
                        state = verified_paths[ip]
                        row["missing_images"] += int(state == "missing")
                        row["corrupt_images"] += int(state == "corrupt")
                    if row["missing_images"] or row["corrupt_images"]:
                        errors.append(f"{p.name}: missing/corrupt image files")
            except (OSError, ValueError, KeyError, TypeError) as e:
                errors.append(f"{p.name}: {e}")
    overlap = sorted(ids_by_split["train"] & ids_by_split["test"])
    if overlap:
        errors.append("official train/test image-ID overlap")
    fingerprint = hashlib.sha256(
        json.dumps(digests, sort_keys=True).encode("utf-8")
    ).hexdigest()
    return _ValidationReport(
        dict(
            status="failed" if errors else "passed",
            errors=errors,
            tasks=rows,
            unique_images={k: len(v) for k, v in ids_by_split.items()},
            cross_split_overlap=overlap,
            annotation_sha256=digests,
            dataset_fingerprint=fingerprint,
            image_checks=(
                "decode"
                if decode
                else ("existence" if train_images and test_images else "partial_or_not_run")
            ),
            annotation_completeness_vs_original_coco="not_checked",
        ),
        train_image_stats=train_image_stats,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--annotations", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--train-images")
    ap.add_argument("--test-images")
    ap.add_argument("--decode", action="store_true")
    ap.add_argument(
        "--release-manifest",
        help="Pinned LFS size/SHA256 manifest; required for release identity",
    )
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dev-fraction", type=float, default=0.2)
    ap.add_argument(
        "--split-output",
        help="Optional path to write compact deterministic fit/dev split JSON when validation passes",
    )
    args = ap.parse_args()
    manifest = (
        json.loads(Path(args.release_manifest).read_text(encoding="utf-8"))
        if args.release_manifest
        else None
    )
    report = validate(
        args.annotations, args.train_images, args.test_images, args.decode, manifest
    )
    report["release_identity"] = manifest["commit"] if manifest else "unverified"
    if report["status"] == "passed":
        dev_split = build_development_split(
            report, seed=args.seed, fraction=args.dev_fraction
        )
        report["development_split"] = dev_split
        if args.split_output:
            split_payload = {
                "seed": dev_split["seed"],
                "fraction": dev_split["fraction"],
                "dataset_fingerprint": report["dataset_fingerprint"],
                "split_fingerprint": dev_split["split_fingerprint"],
                "train_only_policy": dev_split["train_only_policy"],
                "fit_image_ids": dev_split["fit_image_ids"],
                "dev_image_ids": dev_split["dev_image_ids"],
                "per_task": dev_split["per_task"],
            }
            split_path = Path(args.split_output)
            split_path.parent.mkdir(parents=True, exist_ok=True)
            split_path.write_text(
                json.dumps(split_payload, indent=2, allow_nan=False) + "\n",
                encoding="utf-8",
            )
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    summary = {
        k: report[k]
        for k in ("status", "errors", "unique_images", "image_checks")
    }
    print(json.dumps(summary, allow_nan=False))
    raise SystemExit(0 if report["status"] == "passed" else 1)


if __name__ == "__main__":
    main()

"""
Kaggle environment setup — safe to re-run; skips steps already completed.

    %run setup.py

Torch is pre-installed on Kaggle — only installs if missing entirely.
Installs open-clip-torch, ultralytics, pycocotools.
Downloads COCO-Tasks annotations if not already available in /kaggle/input.
"""

import importlib.metadata
import importlib.util
import os
import subprocess
import sys

TORCH_INDEX = "https://download.pytorch.org/whl/cu121"

# ── Helpers ───────────────────────────────────────────────────────────────────
def run(cmd):
    print(f"  $ {' '.join(cmd)}")
    subprocess.check_call(cmd)

def _pkg_version(dist_name):
    try:
        return importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError:
        return None

def _is_importable(*import_names):
    return all(importlib.util.find_spec(n) is not None for n in import_names)

def _find_file(sentinel, *roots, max_depth=6):
    """Traverse folder names only; skip any dir with too many entries (image dirs)."""
    SKIP_THRESHOLD = 500  # annotation dirs have ~30 files; COCO image dirs have 80K+
    def _walk(dirpath, depth):
        if os.path.isfile(os.path.join(dirpath, sentinel)):
            return dirpath
        if depth == 0:
            return None
        subdirs = []
        count   = 0
        try:
            with os.scandir(dirpath) as it:
                for e in it:
                    count += 1
                    if count > SKIP_THRESHOLD:
                        return None  # too many entries — image dir, skip
                    if e.is_dir(follow_symlinks=False):
                        subdirs.append(e.path)
        except OSError:
            return None
        for sub in subdirs:
            result = _walk(sub, depth - 1)
            if result:
                return result
        return None
    for root in roots:
        result = _walk(root, max_depth)
        if result:
            return result
    return None

def _find_coco_images(prefix, *roots, max_depth=6):
    """Stop at first directory containing a file starting with prefix."""
    def _walk(dirpath, depth):
        subdirs = []
        try:
            with os.scandir(dirpath) as it:
                for e in it:
                    if e.is_file(follow_symlinks=False) and e.name.startswith(prefix):
                        return dirpath  # first match — done
                    if e.is_dir(follow_symlinks=False):
                        subdirs.append(e.path)
        except OSError:
            return None
        if depth == 0:
            return None
        for sub in subdirs:
            result = _walk(sub, depth - 1)
            if result:
                return result
        return None
    for root in roots:
        result = _walk(root, max_depth)
        if result:
            return result
    return None

print("=" * 60)
print("Setting up Kaggle environment")
print("=" * 60)

# ── [1/4] Torch ───────────────────────────────────────────────────────────────
print("\n[1/4] Torch ...")
if _is_importable("torch"):
    print(f"  torch {_pkg_version('torch')} already available — skipping.")
else:
    print("  torch not found — installing ...")
    run([sys.executable, "-m", "pip", "install",
         "torch", "torchvision", "torchaudio",
         "--index-url", TORCH_INDEX, "-q"])

# ── [2/4] open-clip-torch + deps ──────────────────────────────────────────────
print("\n[2/4] open-clip-torch + deps ...")
clip_deps    = ["open_clip", "timm", "huggingface_hub", "ftfy", "regex"]
missing_clip = [n for n in clip_deps if not _is_importable(n)]

if not missing_clip:
    print("  open-clip-torch and all deps already installed — skipping.")
else:
    print(f"  Missing: {missing_clip}")
    if not _is_importable("open_clip"):
        run([sys.executable, "-m", "pip", "install",
             "open-clip-torch", "--no-deps", "-q"])
    extra = [n for n in ["timm", "huggingface_hub", "ftfy", "regex"]
             if not _is_importable(n)]
    if extra:
        run([sys.executable, "-m", "pip", "install",
             "timm", "huggingface_hub", "ftfy", "regex", "-q"])

# ── [3/4] ultralytics + pycocotools ──────────────────────────────────────────
print("\n[3/4] ultralytics + pycocotools ...")
det_missing = [n for n in ["ultralytics", "pycocotools"] if not _is_importable(n)]

if not det_missing:
    print("  ultralytics + pycocotools already installed — skipping.")
else:
    print(f"  Missing: {det_missing}")
    run([sys.executable, "-m", "pip", "install",
         "ultralytics", "pycocotools", "-q"])

# ── [4/4] Dataset ─────────────────────────────────────────────────────────────
print("\n[4/4] Dataset setup ...")

# Annotations
ann_dir = _find_file("task_1_train.json", "/kaggle/input")

if ann_dir is not None:
    print(f"  Annotations found       → {ann_dir}")
else:
    print("  ERROR: COCO-Tasks annotations not found.")
    print("  Add the 'sasithinduwara/coco-tasks-annotations' dataset to this notebook via + Add Data.")

if ann_dir:
    missing_train = [f"task_{t}_train.json" for t in range(1, 15)
                     if not os.path.exists(os.path.join(ann_dir, f"task_{t}_train.json"))]
    missing_test  = [f"task_{t}_test.json"  for t in range(1, 15)
                     if not os.path.exists(os.path.join(ann_dir, f"task_{t}_test.json"))]
    if missing_train:
        print(f"  WARNING: {len(missing_train)} train file(s) missing: {missing_train}")
    else:
        print("  All 14 train annotation files verified.")
    if missing_test:
        print(f"  WARNING: {len(missing_test)} test file(s) missing: {missing_test}")
    else:
        print("  All 14 test annotation files verified.")

# COCO images
train_img_dir = _find_coco_images("COCO_train2014_", "/kaggle/input")
val_img_dir   = _find_coco_images("COCO_val2014_",   "/kaggle/input")

if train_img_dir:
    print(f"  COCO train2014 images   → {train_img_dir}")
else:
    print("  WARNING: COCO train2014 images not found.")
    print("    Add COCO 2014 train images dataset before running train.py.")

if val_img_dir:
    print(f"  COCO val2014 images     → {val_img_dir}")
else:
    print("  WARNING: COCO val2014 images not found.")
    print("    Add COCO 2014 val images dataset before running test.py.")

print("\n" + "=" * 60)
all_ok = ann_dir and train_img_dir and val_img_dir
print("Setup complete." if all_ok else "Setup complete (with warnings — see above).")
print("=" * 60)

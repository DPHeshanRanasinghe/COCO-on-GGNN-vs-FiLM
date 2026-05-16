"""
Kaggle environment setup — safe to re-run; skips steps already completed.

    %run /kaggle/input/.../setup.py

Pins torch/torchvision/torchaudio to 2.3.1 (last release supporting P100/sm_60 and T4/sm_75).
Installs open-clip-torch without upgrading torch.
Downloads COCO-Tasks annotations if not already available in /kaggle/input.
"""

import importlib.metadata
import importlib.util
import os
import subprocess
import sys

TORCH_VERSION       = "2.3.1"
TORCHVISION_VERSION = "0.18.1"
TORCHAUDIO_VERSION  = "2.3.1"
TORCH_INDEX         = "https://download.pytorch.org/whl/cu121"

ANNOTATIONS_GITHUB  = "https://github.com/coco-tasks/dataset.git"
ANNOTATIONS_BRANCH  = "cvpr2019"
ANNOTATIONS_DEST    = "/kaggle/working/coco-tasks-annotations"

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

def _find_file(sentinel, *roots):
    """Return first directory containing sentinel, searched in root order."""
    for root in roots:
        for dirpath, _, files in os.walk(root):
            if sentinel in files:
                return dirpath
    return None

def _find_coco_images(prefix, *roots):
    for root in roots:
        for dirpath, _, files in os.walk(root):
            if any(f.startswith(prefix) for f in files):
                return dirpath
    return None

print("=" * 60)
print("Setting up Kaggle environment")
print("=" * 60)

# ── [1/4] Torch ───────────────────────────────────────────────────────────────
print("\n[1/4] Torch ...")
torch_ver = _pkg_version("torch")
# Strip CUDA suffix (e.g. "2.3.1+cu121" → "2.3.1") before comparing
torch_ok  = torch_ver is not None and torch_ver.split("+")[0] == TORCH_VERSION

tv_ver = _pkg_version("torchvision")
tv_ok  = tv_ver is not None and tv_ver.split("+")[0] == TORCHVISION_VERSION

ta_ver = _pkg_version("torchaudio")
ta_ok  = ta_ver is not None and ta_ver.split("+")[0] == TORCHAUDIO_VERSION

if torch_ok and tv_ok and ta_ok:
    print(f"  torch {torch_ver} + torchvision {tv_ver} + torchaudio {ta_ver} already installed — skipping.")
else:
    if torch_ver:
        print(f"  Found torch {torch_ver}, want {TORCH_VERSION} — reinstalling ...")
    else:
        print("  torch not found — installing ...")
    run([sys.executable, "-m", "pip", "install",
         f"torch=={TORCH_VERSION}",
         f"torchvision=={TORCHVISION_VERSION}",
         f"torchaudio=={TORCHAUDIO_VERSION}",
         "--index-url", TORCH_INDEX, "-q"])

# ── [2/4] open-clip-torch + deps ──────────────────────────────────────────────
print("\n[2/4] open-clip-torch + deps ...")
clip_deps = ["open_clip", "timm", "huggingface_hub", "ftfy", "regex"]
missing_clip = [n for n in clip_deps if not _is_importable(n)]

if not missing_clip:
    print("  open-clip-torch and all deps already installed — skipping.")
else:
    print(f"  Missing: {missing_clip}")
    if not _is_importable("open_clip"):
        run([sys.executable, "-m", "pip", "install",
             "open-clip-torch", "--no-deps", "-q"])
    extra_missing = [n for n in ["timm", "huggingface_hub", "ftfy", "regex"]
                     if not _is_importable(n)]
    if extra_missing:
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

# ── Annotations ───────────────────────────────────────────────────────────────
ann_dir = _find_file("task_1_train.json", "/kaggle/input", ANNOTATIONS_DEST)

if ann_dir is not None:
    print(f"  Annotations found       → {ann_dir}")
else:
    dest_exists = os.path.isdir(ANNOTATIONS_DEST)
    if dest_exists:
        # Repo already cloned but LFS files weren't pulled
        print("  Repo directory exists but annotation files missing — running lfs pull ...")
        try:
            run(["git", "-C", ANNOTATIONS_DEST, "lfs", "pull"])
            ann_dir = _find_file("task_1_train.json", ANNOTATIONS_DEST)
            if ann_dir:
                print(f"  Annotations ready       → {ann_dir}")
            else:
                print("  ERROR: lfs pull did not resolve annotation files.")
        except subprocess.CalledProcessError as e:
            print(f"  ERROR: git lfs pull failed ({e}).")
    else:
        print("  Annotations not found — cloning from GitHub ...")
        try:
            run(["git", "lfs", "install", "--skip-repo"])
            run(["git", "clone", "-b", ANNOTATIONS_BRANCH, "--depth", "1",
                 ANNOTATIONS_GITHUB, ANNOTATIONS_DEST])
            ann_dir = _find_file("task_1_train.json", ANNOTATIONS_DEST)
            if ann_dir:
                print(f"  Annotations downloaded  → {ann_dir}")
            else:
                # Clone ok but LFS pointers unresolved — try an explicit pull
                print("  Clone succeeded but files unresolved — running lfs pull ...")
                try:
                    run(["git", "-C", ANNOTATIONS_DEST, "lfs", "pull"])
                    ann_dir = _find_file("task_1_train.json", ANNOTATIONS_DEST)
                    if ann_dir:
                        print(f"  Annotations ready       → {ann_dir}")
                    else:
                        print("  ERROR: lfs pull did not resolve annotation files.")
                except subprocess.CalledProcessError:
                    print("  ERROR: git lfs pull failed.")
        except subprocess.CalledProcessError as e:
            print(f"  ERROR: Could not clone annotations ({e}).")
            print("  Options:")
            print("    1. Add the coco-tasks-annotations dataset to this Kaggle notebook, OR")
            print(f"    2. Run: git clone -b {ANNOTATIONS_BRANCH} {ANNOTATIONS_GITHUB}")

# Verify all 14 task files are present
if ann_dir:
    missing_train = [f"task_{t}_train.json" for t in range(1, 15)
                     if not os.path.exists(os.path.join(ann_dir, f"task_{t}_train.json"))]
    missing_test  = [f"task_{t}_test.json"  for t in range(1, 15)
                     if not os.path.exists(os.path.join(ann_dir, f"task_{t}_test.json"))]
    if missing_train:
        print(f"  WARNING: {len(missing_train)} train annotation file(s) missing: {missing_train}")
    else:
        print("  All 14 train annotation files verified.")
    if missing_test:
        print(f"  WARNING: {len(missing_test)} test annotation file(s) missing: {missing_test}")
    else:
        print("  All 14 test annotation files verified.")

# ── COCO Images ───────────────────────────────────────────────────────────────
train_img_dir = _find_coco_images("COCO_train2014_", "/kaggle/input")
val_img_dir   = _find_coco_images("COCO_val2014_",   "/kaggle/input")

if train_img_dir:
    print(f"  COCO train2014 images   → {train_img_dir}")
else:
    print("  WARNING: COCO train2014 images not found in /kaggle/input.")
    print("    Add a dataset containing COCO 2014 train images before running train.py.")
    print("    (Images follow the pattern COCO_train2014_<12-digit-id>.jpg)")

if val_img_dir:
    print(f"  COCO val2014 images     → {val_img_dir}")
else:
    print("  WARNING: COCO val2014 images not found in /kaggle/input.")
    print("    Add a dataset containing COCO 2014 val images before running test.py.")
    print("    (Images follow the pattern COCO_val2014_<12-digit-id>.jpg)")

print("\n" + "=" * 60)
all_ok = ann_dir and train_img_dir and val_img_dir
print("Setup complete." if all_ok else "Setup complete (with warnings — see above).")
print("=" * 60)

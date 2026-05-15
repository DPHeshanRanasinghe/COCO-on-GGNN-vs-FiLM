"""
Kaggle environment setup — run this ONCE per session before train.py / test.py.

    %run /kaggle/input/.../setup.py

Pins torch to 2.3.1 (last release supporting P100/sm_60 and T4/sm_75).
Installs open-clip-torch without upgrading torch.
Downloads COCO-Tasks annotations if not already available in /kaggle/input.
"""

import os, subprocess, sys

TORCH_VERSION       = "2.3.1"
TORCHVISION_VERSION = "0.18.1"
TORCH_INDEX         = "https://download.pytorch.org/whl/cu121"

ANNOTATIONS_GITHUB  = "https://github.com/coco-tasks/dataset.git"
ANNOTATIONS_BRANCH  = "cvpr2019"
ANNOTATIONS_DEST    = "/kaggle/working/coco-tasks-annotations"

def run(cmd):
    print(f"  $ {' '.join(cmd)}")
    subprocess.check_call(cmd)

print("=" * 60)
print("Setting up Kaggle environment")
print("=" * 60)

print("\n[1/4] Installing torch 2.3.1 (cu121) ...")
run([sys.executable, "-m", "pip", "install",
     f"torch=={TORCH_VERSION}",
     f"torchvision=={TORCHVISION_VERSION}",
     "--index-url", TORCH_INDEX, "-q"])

print("\n[2/4] Installing open-clip-torch (no torch upgrade) ...")
run([sys.executable, "-m", "pip", "install",
     "open-clip-torch", "--no-deps", "-q"])
run([sys.executable, "-m", "pip", "install",
     "timm", "huggingface_hub", "ftfy", "regex", "-q"])

print("\n[3/4] Installing ultralytics + pycocotools ...")
run([sys.executable, "-m", "pip", "install",
     "ultralytics", "pycocotools", "-q"])

print("\n[4/4] Dataset setup ...")

# ── Helpers ───────────────────────────────────────────────────────────────────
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

# ── Annotations ───────────────────────────────────────────────────────────────
# Check /kaggle/input first (user-added Kaggle dataset), then the working dir
ann_dir = _find_file("task_1_train.json", "/kaggle/input", ANNOTATIONS_DEST)

if ann_dir is None:
    print("  COCO-Tasks annotations not found — downloading from GitHub ...")
    try:
        run(["git", "lfs", "install", "--skip-repo"])
        run(["git", "clone", "-b", ANNOTATIONS_BRANCH, "--depth", "1",
             ANNOTATIONS_GITHUB, ANNOTATIONS_DEST])
        ann_dir = _find_file("task_1_train.json", ANNOTATIONS_DEST)
        if ann_dir:
            print(f"  Annotations downloaded  → {ann_dir}")
        else:
            # Clone succeeded but LFS pointers weren't resolved — pull manually
            print("  Clone succeeded but task_1_train.json not found.")
            print("  Git-LFS may not have pulled the files. Attempting lfs pull ...")
            try:
                run(["git", "-C", ANNOTATIONS_DEST, "lfs", "pull"])
                ann_dir = _find_file("task_1_train.json", ANNOTATIONS_DEST)
                if ann_dir:
                    print(f"  Annotations ready       → {ann_dir}")
                else:
                    print("  ERROR: lfs pull did not resolve annotation files.")
            except subprocess.CalledProcessError:
                print("  ERROR: git lfs pull failed. Annotation files are missing.")
    except subprocess.CalledProcessError as e:
        print(f"  ERROR: Could not clone annotations ({e}).")
        print("  Options:")
        print("    1. Add the coco-tasks-annotations dataset to this Kaggle notebook, OR")
        print("    2. Run in a terminal:")
        print(f"         git clone -b {ANNOTATIONS_BRANCH} {ANNOTATIONS_GITHUB}")
else:
    print(f"  Annotations found       → {ann_dir}")

# Verify all 14 task files are present
if ann_dir:
    missing = [f"task_{t}_train.json" for t in range(1, 15)
               if not os.path.exists(os.path.join(ann_dir, f"task_{t}_train.json"))]
    if missing:
        print(f"  WARNING: {len(missing)} annotation files missing: {missing}")
    else:
        print("  All 14 task annotation files verified (train).")

    missing_test = [f"task_{t}_test.json" for t in range(1, 15)
                    if not os.path.exists(os.path.join(ann_dir, f"task_{t}_test.json"))]
    if missing_test:
        print(f"  WARNING: {len(missing_test)} annotation files missing: {missing_test}")
    else:
        print("  All 14 task annotation files verified (test).")

# ── COCO Images ───────────────────────────────────────────────────────────────
train_img_dir = _find_coco_images("COCO_train2014_", "/kaggle/input")
val_img_dir   = _find_coco_images("COCO_val2014_",   "/kaggle/input")

if train_img_dir:
    print(f"  COCO train2014 images   → {train_img_dir}")
else:
    print("  WARNING: COCO train2014 images not found in /kaggle/input.")
    print("    Add a dataset containing COCO 2014 train images to this notebook.")
    print("    (Images follow the naming pattern COCO_train2014_<12-digit-id>.jpg)")

if val_img_dir:
    print(f"  COCO val2014 images     → {val_img_dir}")
else:
    print("  WARNING: COCO val2014 images not found in /kaggle/input.")
    print("    Add a dataset containing COCO 2014 val images to this notebook.")
    print("    (Images follow the naming pattern COCO_val2014_<12-digit-id>.jpg)")

print("\n" + "=" * 60)
all_ok = ann_dir and train_img_dir and val_img_dir
print("Setup complete." if all_ok else "Setup complete (with warnings — see above).")
print("=" * 60)

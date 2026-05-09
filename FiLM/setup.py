"""
Kaggle environment setup — run this ONCE per session before train.py / test.py.

    %run /kaggle/input/.../setup.py

Pins torch to 2.3.1 (last release supporting P100/sm_60 and T4/sm_75).
Installs open-clip-torch without upgrading torch.
"""

import subprocess, sys

TORCH_VERSION     = "2.3.1"
TORCHVISION_VERSION = "0.18.1"
TORCH_INDEX       = "https://download.pytorch.org/whl/cu121"

def run(cmd):
    print(f"  $ {' '.join(cmd)}")
    subprocess.check_call(cmd)

print("=" * 60)
print("Setting up Kaggle environment")
print("=" * 60)

print("\n[1/3] Installing torch 2.3.1 (cu121) ...")
run([sys.executable, "-m", "pip", "install",
     f"torch=={TORCH_VERSION}",
     f"torchvision=={TORCHVISION_VERSION}",
     "--index-url", TORCH_INDEX, "-q"])

print("\n[2/3] Installing open-clip-torch (no torch upgrade) ...")
run([sys.executable, "-m", "pip", "install",
     "open-clip-torch", "--no-deps", "-q"])
run([sys.executable, "-m", "pip", "install",
     "timm", "huggingface_hub", "ftfy", "regex", "-q"])

print("\n[3/3] Installing ultralytics + pycocotools ...")
run([sys.executable, "-m", "pip", "install",
     "ultralytics", "pycocotools", "-q"])

print("\n" + "=" * 60)
print("Setup complete. You can now run train.py or test.py.")
print("=" * 60)

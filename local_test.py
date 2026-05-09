"""
local_test.py — FiLM pipeline local CPU benchmark
Pipeline: YOLOv8n (FP32) + MobileCLIP2-S0 + FiLM

Runs on all images in test_images/, outputs annotated results to test_images/outputs/.
Times each pipeline stage independently.

Usage:
    python local_test.py                       # FP32 baseline, task 10, all images
    python local_test.py --clip int8           # static INT8 MobileCLIP2-S0 (ONNX Runtime)
    python local_test.py --task 2              # change task
    python local_test.py --task all            # all 14 tasks
    python local_test.py --runs 5             # more runs for stable averages
    python local_test.py --image photo.jpg    # single image only
"""

import os, sys, argparse, time
import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageDraw

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT            = os.path.dirname(os.path.abspath(__file__))
FILM_WEIGHTS    = os.path.join(ROOT, "FiLM", "Outputs", "film_final.pth")
TEST_IMAGES     = os.path.join(ROOT, "test_images")
OUTPUT_DIR      = os.path.join(TEST_IMAGES, "outputs")
CLIP_FP32_ONNX  = os.path.join(ROOT, "mclip2s0_fp32.onnx")
CLIP_PREP_ONNX  = os.path.join(ROOT, "mclip2s0_prep.onnx")
CLIP_INT8_ONNX  = os.path.join(ROOT, "mclip2s0_int8.onnx")
os.makedirs(OUTPUT_DIR, exist_ok=True)

CONF_THRESH      = 0.2   # YOLO detection threshold
CLIP_CONF_THRESH = 0.0   # pre-filter before MobileCLIP2-S0; 0.0 = encode all detections
MAX_CROPS        = 0     # cap crops fed to MobileCLIP2-S0; 0 = no cap
DEVICE           = torch.device("cpu")

# ── Task prompts ──────────────────────────────────────────────────────────────
TASK_PROMPTS = {
    1:  "step on something to reach the top of a shelf",
    2:  "sit comfortably",
    3:  "place flowers in something",
    4:  "get potatoes out of fire",
    5:  "water a plant",
    6:  "get lemon out of tea",
    7:  "dig a hole",
    8:  "open a bottle of beer",
    9:  "open a parcel",
    10: "serve wine",
    11: "pour sugar",
    12: "smear butter",
    13: "extinguish fire",
    14: "pound a carpet",
}

# ── FiLM model ────────────────────────────────────────────────────────────────
CLIP_DIM = 512
FILM_DIM = 256

class FiLMGenerator(nn.Module):
    def __init__(self, text_dim=CLIP_DIM, film_dim=FILM_DIM, out_dim=CLIP_DIM):
        super().__init__()
        self.gamma_net = nn.Sequential(
            nn.Linear(text_dim, film_dim), nn.ReLU(),
            nn.Linear(film_dim, out_dim),
        )
        self.beta_net = nn.Sequential(
            nn.Linear(text_dim, film_dim), nn.ReLU(),
            nn.Linear(film_dim, out_dim),
        )
    def forward(self, text_feat):
        return self.gamma_net(text_feat), self.beta_net(text_feat)

class FiLMScorer(nn.Module):
    def __init__(self, clip_dim=CLIP_DIM, film_dim=FILM_DIM):
        super().__init__()
        self.film_gen = FiLMGenerator(text_dim=clip_dim, film_dim=film_dim, out_dim=clip_dim)
        self.scorer   = nn.Sequential(
            nn.Linear(clip_dim, film_dim),    nn.ReLU(),
            nn.Linear(film_dim, film_dim//2), nn.ReLU(),
            nn.Linear(film_dim//2, 1),        nn.Sigmoid(),
        )
    def forward(self, img_feats, text_feat, det_scores):
        N = img_feats.size(0)
        if N == 0: return torch.zeros(0)
        gamma, beta = self.film_gen(text_feat)
        modulated = gamma.unsqueeze(0) * img_feats + beta.unsqueeze(0)
        modulated = modulated * det_scores.unsqueeze(1)
        return self.scorer(modulated).squeeze(1)


# ── ONNX export wrapper ───────────────────────────────────────────────────────
class CLIPVisualWrapper(nn.Module):
    """Wraps clip_model.visual for ONNX export."""
    def __init__(self, clip_model):
        super().__init__()
        self.visual = clip_model.visual
    def forward(self, x):
        return self.visual(x)


# ── Calibration reader for static INT8 ───────────────────────────────────────
class MobileCLIPCalibReader:
    """
    Feeds full images + 5 grid crops per image as calibration samples.
    Captures a diverse range of activation distributions without needing COCO.
    """
    def __init__(self, test_dir, clip_preprocess, input_name, n_samples=60):
        self.input_name = input_name
        self.data       = []
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        files = sorted(f for f in os.listdir(test_dir)
                       if os.path.splitext(f)[1].lower() in exts)
        for fname in files:
            try:
                img = Image.open(os.path.join(test_dir, fname)).convert("RGB")
            except Exception:
                continue
            W, H = img.size
            self.data.append(clip_preprocess(img).unsqueeze(0).numpy())
            for x0, y0, x1, y1 in [
                (0,    0,    W//2, H//2),
                (W//2, 0,    W,    H//2),
                (W//4, H//4, 3*W//4, 3*H//4),
                (0,    H//2, W//2, H),
                (W//2, H//2, W,    H),
            ]:
                if x1 > x0 and y1 > y0:
                    self.data.append(
                        clip_preprocess(img.crop((x0, y0, x1, y1))).unsqueeze(0).numpy())
        self.data  = self.data[:n_samples]
        self._idx  = 0
        print(f"    Calibration samples: {len(self.data)}")

    def get_next(self):
        if self._idx >= len(self.data):
            return None
        out = {self.input_name: self.data[self._idx]}
        self._idx += 1
        return out

    def rewind(self):
        self._idx = 0


# ── MobileCLIP static INT8 ONNX pipeline ─────────────────────────────────────
def _is_valid_onnx(path, min_mb=5.0):
    return os.path.exists(path) and os.path.getsize(path) > min_mb * 1e6


def prepare_mobileclip_int8(clip_model, clip_preprocess):
    """
    1. Export visual encoder to FP32 ONNX.
    2. Consolidate external weight file (PyTorch 2.11 dynamo exporter quirk).
    3. Run quant_pre_process for shape inference.
    4. Static INT8 calibration using test_images/ crops.
    Cached — only runs once. Returns path to INT8 ONNX.
    """
    import onnx
    import onnxruntime as ort
    from onnxruntime.quantization import quantize_static, QuantType, QuantFormat

    if _is_valid_onnx(CLIP_INT8_ONNX):
        mb = os.path.getsize(CLIP_INT8_ONNX) / 1e6
        print(f"  Using cached INT8 MobileCLIP2-S0 ({mb:.1f} MB)")
        return CLIP_INT8_ONNX

    # ── Step 1: Export FP32 ONNX ────────────────────────────────────────────
    if not _is_valid_onnx(CLIP_FP32_ONNX):
        for stale in [CLIP_FP32_ONNX, CLIP_FP32_ONNX + ".data"]:
            if os.path.exists(stale):
                os.remove(stale)

        print("  Exporting MobileCLIP2-S0 visual encoder → FP32 ONNX ...")
        _dummy   = clip_preprocess(Image.fromarray(
            np.zeros((256, 256, 3), dtype=np.uint8)))
        _, H, W  = _dummy.shape
        dummy_in = torch.randn(1, 3, H, W)
        wrapper  = CLIPVisualWrapper(clip_model).eval()

        try:
            torch.onnx.export(
                wrapper, dummy_in, CLIP_FP32_ONNX,
                opset_version=14,
                input_names=["image"], output_names=["features"],
                dynamic_axes={"image": {0: "batch"}, "features": {0: "batch"}},
                do_constant_folding=True,
            )
        except Exception as e:
            sys.exit(f"  ONNX export failed: {e}")

        # ── Consolidate external weight file ──────────────────────────────
        # PyTorch 2.11 dynamo exporter writes weights to a separate .data file.
        # Re-save with save_as_external_data=False to get one self-contained file
        # that the ONNX Runtime quantizer can fully inspect.
        ext_data = CLIP_FP32_ONNX + ".data"
        if os.path.exists(ext_data) or not _is_valid_onnx(CLIP_FP32_ONNX):
            print("  Consolidating external weight file into single ONNX ...")
            model = onnx.load(CLIP_FP32_ONNX, load_external_data=True)
            onnx.save_model(model, CLIP_FP32_ONNX, save_as_external_data=False)
            if os.path.exists(ext_data):
                os.remove(ext_data)

        fp32_mb = os.path.getsize(CLIP_FP32_ONNX) / 1e6
        print(f"  FP32 ONNX: {CLIP_FP32_ONNX} ({fp32_mb:.1f} MB, self-contained)")

    # ── Step 2: quant_pre_process (shape inference) ──────────────────────────
    source_for_quant = CLIP_FP32_ONNX
    if not _is_valid_onnx(CLIP_PREP_ONNX):
        print("  Running shape inference (quant_pre_process) ...")
        try:
            from onnxruntime.quantization.shape_inference import quant_pre_process
            # skip_symbolic_shape=True required for opset 18 dynamo-exported models
            quant_pre_process(CLIP_FP32_ONNX, CLIP_PREP_ONNX,
                              skip_symbolic_shape=True)
            source_for_quant = CLIP_PREP_ONNX
            print(f"    Shape-inferred model: {os.path.getsize(CLIP_PREP_ONNX)/1e6:.1f} MB")
        except Exception as e:
            print(f"  quant_pre_process skipped ({e!r}), using FP32 directly.")

    # ── Step 3: Calibration data ─────────────────────────────────────────────
    print("  Collecting calibration data from test_images/ ...")
    _sess       = ort.InferenceSession(source_for_quant,
                                       providers=["CPUExecutionProvider"])
    input_name  = _sess.get_inputs()[0].name
    del _sess
    calib       = MobileCLIPCalibReader(TEST_IMAGES, clip_preprocess, input_name)

    if not calib.data:
        sys.exit("  No images in test_images/ for calibration.")

    # ── Step 4: Static INT8 quantization ─────────────────────────────────────
    # QOperator format fuses Q/DQ into QLinearConv/QLinearMatMul — faster than
    # QDQ on x86 CPUs because the quantize/dequantize overhead is eliminated.
    # per_channel=False: avoids "Axis 1 out-of-range" on rank-1 layer-scale
    # weights in FastViT (rank-1 tensors can't be per-channel quantized).
    print("  Quantizing to static INT8 (QOperator format, per-tensor) ...")
    try:
        quantize_static(
            source_for_quant, CLIP_INT8_ONNX, calib,
            weight_type=QuantType.QInt8,
            activation_type=QuantType.QUInt8,
            quant_format=QuantFormat.QOperator,
            per_channel=False,
        )
        method = "static INT8 QOperator"
    except Exception as e:
        print(f"  Static INT8 failed ({e}), falling back to dynamic INT8 ...")
        from onnxruntime.quantization import quantize_dynamic
        quantize_dynamic(source_for_quant, CLIP_INT8_ONNX,
                         weight_type=QuantType.QInt8)
        method = "dynamic INT8 (fallback)"

    fp32_mb = os.path.getsize(CLIP_FP32_ONNX) / 1e6
    int8_mb = os.path.getsize(CLIP_INT8_ONNX) / 1e6
    ratio   = fp32_mb / int8_mb if int8_mb else 0
    print(f"  {method}: {fp32_mb:.1f} MB → {int8_mb:.1f} MB  "
          f"({ratio:.1f}× smaller)")
    return CLIP_INT8_ONNX


# ── ONNX Runtime image encoder ────────────────────────────────────────────────
class ONNXClipEncoder:
    """Drop-in for clip_model — uses ONNX Runtime for image encoding."""
    def __init__(self, onnx_path):
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = os.cpu_count() or 4
        opts.inter_op_num_threads = 1
        self.session    = ort.InferenceSession(
            onnx_path, opts, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        print(f"  ORT session: {os.path.basename(onnx_path)}"
              f"  [{self.session.get_providers()[0]}]"
              f"  threads={opts.intra_op_num_threads}")

    def encode_image(self, crops_tensor):
        out   = self.session.run(None, {self.input_name: crops_tensor.numpy()})[0]
        out_t = torch.from_numpy(out)
        return out_t / out_t.norm(dim=-1, keepdim=True)

    def to(self, device): return self   # already CPU


# ── Model loading ─────────────────────────────────────────────────────────────
def load_models(clip_mode="fp32"):
    try:
        import open_clip
    except ImportError:
        sys.exit("Missing: pip install open-clip-torch")
    try:
        from ultralytics import YOLO
    except ImportError:
        sys.exit("Missing: pip install ultralytics")

    print(f"\n  Device    : {DEVICE}")
    print(f"  CLIP mode : {clip_mode.upper()}")
    if not os.path.exists(FILM_WEIGHTS):
        sys.exit(f"FiLM weights not found: {FILM_WEIGHTS}")

    print("\nLoading YOLOv8n FP32 ...")
    yolo = YOLO("yolov8n.pt")

    print("Loading MobileCLIP2-S0 ...")
    clip_model, _, clip_preprocess = open_clip.create_model_and_transforms(
        "MobileCLIP2-S0", pretrained="dfndr2b")
    clip_tokenizer = open_clip.get_tokenizer("MobileCLIP2-S0")
    clip_model.eval().to(DEVICE)

    print("Pre-encoding task text features ...")
    with torch.no_grad():
        task_text_features = {}
        for tid, prompt in TASK_PROMPTS.items():
            t = clip_tokenizer([prompt]).to(DEVICE)
            f = clip_model.encode_text(t)
            f = f / f.norm(dim=-1, keepdim=True)
            task_text_features[tid] = f.squeeze(0)

    if clip_mode == "int8":
        print("\nPreparing INT8 MobileCLIP2-S0 (first run exports + quantizes) ...")
        int8_path    = prepare_mobileclip_int8(clip_model, clip_preprocess)
        clip_encoder = ONNXClipEncoder(int8_path)
    else:
        clip_encoder = clip_model

    print("\nLoading FiLM weights ...")
    film = FiLMScorer().to(DEVICE)
    film.load_state_dict(torch.load(FILM_WEIGHTS, map_location=DEVICE))
    film.eval()

    print("\nAll models ready.\n")
    return yolo, clip_encoder, clip_preprocess, clip_tokenizer, task_text_features, film


# ── Timing helper ─────────────────────────────────────────────────────────────
class Timer:
    def __init__(self):
        self.records = {}

    def start(self):
        self._t = time.perf_counter()

    def stop(self, label):
        elapsed = (time.perf_counter() - self._t) * 1000
        self.records.setdefault(label, []).append(elapsed)
        return elapsed

    def mean(self, label):
        vals = self.records.get(label, [])
        return sum(vals) / len(vals) if vals else 0.0

    def print_table(self):
        stages = ["YOLO detection", "MobileCLIP image", "MobileCLIP text", "FiLM reasoning"]
        total  = sum(self.mean(s) for s in stages)
        print(f"\n  {'Stage':<22} {'Mean (ms)':>10}  {'%':>4}")
        print(f"  {'-'*42}")
        for s in stages:
            pct = 100 * self.mean(s) / total if total else 0
            print(f"  {s:<22} {self.mean(s):>10.2f}  {pct:>3.0f}%")
        print(f"  {'-'*42}")
        print(f"  {'TOTAL':<22} {total:>10.2f}")
        print(f"  {'FPS':<22} {1000/total:>10.1f}" if total else "")
        return total


# ── Single-image inference ────────────────────────────────────────────────────
@torch.no_grad()
def run_inference(image_pil, task_id, models, timer):
    yolo, clip_encoder, clip_preprocess, clip_tokenizer, task_text_features, film = models

    timer.start()
    res     = yolo(image_pil, conf=CONF_THRESH, verbose=False)
    boxes   = res[0].boxes.xyxy.cpu().numpy().tolist()
    confs   = res[0].boxes.conf.cpu().numpy().tolist()
    classes = res[0].boxes.cls.cpu().numpy().tolist()
    names   = res[0].names
    timer.stop("YOLO detection")

    if not boxes:
        return []

    # Confidence pre-filter + max-crop cap before expensive MobileCLIP.
    # Sort by conf descending so the cap keeps the most confident detections.
    order = sorted(range(len(confs)), key=lambda i: confs[i], reverse=True)
    if CLIP_CONF_THRESH > 0:
        order = [i for i in order if confs[i] >= CLIP_CONF_THRESH] or order
    if MAX_CROPS > 0:
        order = order[:MAX_CROPS]
    boxes   = [boxes[i]   for i in order]
    confs   = [confs[i]   for i in order]
    classes = [classes[i] for i in order]

    timer.start()
    W, H  = image_pil.size
    crops = []
    for box in boxes:
        x1 = max(0, int(box[0])); y1 = max(0, int(box[1]))
        x2 = min(W, int(box[2])); y2 = min(H, int(box[3]))
        if x2 <= x1 or y2 <= y1: x1, y1, x2, y2 = 0, 0, W, H
        crops.append(clip_preprocess(image_pil.crop((x1, y1, x2, y2))))
    crops_tensor = torch.stack(crops).to(DEVICE)
    img_feats    = clip_encoder.encode_image(crops_tensor)
    if not isinstance(clip_encoder, ONNXClipEncoder):
        img_feats = img_feats / img_feats.norm(dim=-1, keepdim=True)
    timer.stop("MobileCLIP image")

    timer.start()
    text_feat = task_text_features[task_id]
    timer.stop("MobileCLIP text")

    timer.start()
    confs_t = torch.tensor(confs, dtype=torch.float32).to(DEVICE)
    scores  = film(img_feats.to(DEVICE), text_feat, confs_t).numpy()
    timer.stop("FiLM reasoning")

    final_scores = np.array(confs) * scores
    ranked = sorted(zip(boxes, final_scores, classes),
                    key=lambda x: x[1], reverse=True)
    return [(b, s, names[int(c)]) for b, s, c in ranked]


# ── Draw + save ───────────────────────────────────────────────────────────────
def draw_and_save(image_pil, predictions, task_id, image_name):
    img  = image_pil.copy()
    draw = ImageDraw.Draw(img)
    if not predictions:
        draw.text((10, 10), f"Task {task_id}: no detections", fill="red")
    else:
        best_box, best_score, best_cls = predictions[0]
        x1, y1, x2, y2 = map(int, best_box)
        draw.rectangle([x1, y1, x2, y2], outline="cyan", width=3)
        label = f"[T{task_id}] {best_cls} {best_score:.3f}"
        draw.rectangle([x1, max(0, y1-22), x1+len(label)*7, y1], fill="cyan")
        draw.text((x1+3, max(0, y1-20)), label, fill="black")
        for box, _, _ in predictions[1:4]:
            bx1, by1, bx2, by2 = map(int, box)
            draw.rectangle([bx1, by1, bx2, by2], outline="gray", width=1)
    stem     = os.path.splitext(image_name)[0]
    out_path = os.path.join(OUTPUT_DIR, f"{stem}_task{task_id:02d}.jpg")
    img.save(out_path)
    return out_path


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--clip",  choices=["fp32", "int8"], default="fp32",
                        help="MobileCLIP: fp32 PyTorch (default) or int8 ONNX static quant")
    parser.add_argument("--task",  default="10",
                        help="Task 1-14 or 'all' (default: 10)")
    parser.add_argument("--image", default=None,
                        help="Single filename inside test_images/")
    parser.add_argument("--runs",  type=int, default=3,
                        help="Timed runs per image (default: 3)")
    parser.add_argument("--conf",  type=float, default=CONF_THRESH,
                        help="YOLO confidence threshold (default: 0.2)")
    parser.add_argument("--clip_conf", type=float, default=0.0,
                        help="Pre-filter YOLO crops below this conf before MobileCLIP (default: 0 = off)")
    parser.add_argument("--max_crops", type=int, default=0,
                        help="Max crops to encode with MobileCLIP (default: 0 = no cap)")
    args = parser.parse_args()

    if args.task.lower() == "all":
        task_ids = list(range(1, 15))
    else:
        try:
            task_ids = [int(args.task)]; assert 1 <= task_ids[0] <= 14
        except Exception:
            sys.exit("--task must be 1-14 or 'all'")

    global CLIP_CONF_THRESH, MAX_CROPS
    CLIP_CONF_THRESH = args.clip_conf
    MAX_CROPS        = args.max_crops

    if args.image:
        image_files = [args.image]
    else:
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        image_files = sorted(f for f in os.listdir(TEST_IMAGES)
                             if os.path.splitext(f)[1].lower() in exts)
        if not image_files:
            sys.exit(f"No images in {TEST_IMAGES}")

    print("=" * 55)
    print("  FiLM CPU Pipeline — Local Benchmark")
    print("=" * 55)
    print(f"  Images    : {len(image_files)}")
    print(f"  Tasks     : {task_ids}")
    print(f"  Runs/img  : {args.runs}")
    print(f"  YOLO      : FP32 PyTorch")
    print(f"  MobileClip2-S0: {args.clip.upper()}")
    parts = []
    if args.clip_conf > 0: parts.append(f"conf>={args.clip_conf}")
    if args.max_crops > 0: parts.append(f"top-{args.max_crops}")
    print(f"  CLIP crops: {', '.join(parts) if parts else 'all detections'}")
    print(f"  Output    : {OUTPUT_DIR}")
    print("=" * 55)

    models       = load_models(clip_mode=args.clip)
    global_timer = Timer()

    for image_name in image_files:
        img_path = os.path.join(TEST_IMAGES, image_name)
        try:
            image_pil = Image.open(img_path).convert("RGB")
        except Exception as e:
            print(f"  Skipping {image_name}: {e}"); continue

        print(f"\nImage: {image_name}  ({image_pil.width}×{image_pil.height})")

        for task_id in task_ids:
            timer = Timer(); predictions = []
            run_inference(image_pil, task_id, models, Timer())   # warmup
            for _ in range(args.runs):
                predictions = run_inference(image_pil, task_id, models, timer)
            for label, vals in timer.records.items():
                global_timer.records.setdefault(label, []).extend(vals)

            print(f"\n  Task {task_id:2d}: \"{TASK_PROMPTS[task_id]}\"")
            timer.print_table()
            if predictions:
                print(f"  Best : {predictions[0][2]} (score={predictions[0][1]:.4f})")
            else:
                print("  Best : no objects detected")
            print(f"  Saved: {draw_and_save(image_pil, predictions, task_id, image_name)}")

    stages     = ["YOLO detection", "MobileCLIP image", "MobileCLIP text", "FiLM reasoning"]
    total_mean = sum(global_timer.mean(s) for s in stages)
    print("\n" + "=" * 55)
    print(f"  GLOBAL AVERAGE — YOLO FP32 + MobileCLIP2-S0 {args.clip.upper()}")
    print("=" * 55)
    print(f"  {'Stage':<22} {'Mean (ms)':>10}  {'%':>4}")
    print(f"  {'-'*42}")
    for s in stages:
        pct = 100 * global_timer.mean(s) / total_mean if total_mean else 0
        print(f"  {s:<22} {global_timer.mean(s):>10.2f}  {pct:>3.0f}%")
    print(f"  {'-'*42}")
    print(f"  {'TOTAL':<22} {total_mean:>10.2f}")
    if total_mean:
        print(f"  {'FPS':<22} {1000/total_mean:>10.1f}")
    print("=" * 55)

if __name__ == "__main__":
    main()

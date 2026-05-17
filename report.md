# Task-Aware Object Detection with GGNN and FiLM on COCO-Tasks
### A Lightweight Pipeline for Edge Deployment — Software Comparison and Hardware Roadmap

**Authors:** Team DVCon Demo &nbsp;|&nbsp; **Date:** May 2026 &nbsp;|&nbsp; **Target platform:** Genesys-2 (Xilinx Kintex-7) + PYNQ

---

## Abstract

We present a task-aware object detection system that selects the most suitable object in a scene for a given natural-language task. The pipeline couples a YOLOv8n detector with a MobileCLIP-S1 vision-language encoder and a small learnable reasoning module — either a Gated Graph Neural Network (GGNN) or Feature-wise Linear Modulation (FiLM). Both models are trained on the COCO-Tasks dataset (14 tasks, 25 K images). FiLM achieves **0.3015 mAP@0.5** (vs. 0.2680 for GGNN) with 164 K fewer parameters and 35% faster reasoning. INT8 static quantization compresses the MobileCLIP encoder 3.8× (89.4 → 23.6 MB) but degrades CPU throughput due to FastViT's depthwise-convolution memory wall. These findings directly motivate FPGA deployment, where custom INT8 MAC arrays and on-chip weight storage are projected to deliver a **6–10× speedup** over the FP32 CPU baseline.

---

## 1. Software Pipeline

```
 Input Image
     │
     ▼
 ┌─────────────────────────────┐
 │  YOLOv8n (FP32, conf ≥ 0.2) │  ← 14–29 ms  (5–14% of total)
 │  Detects all objects        │
 └────────────┬────────────────┘
              │  N bounding boxes + confidences
              ▼
 ┌─────────────────────────────┐   Natural-language query
 │  MobileCLIP-S1 Image Enc.  │       │
 │  Crop each box → [N, 512]  │   ┌───▼──────────────────┐
 └────────────┬────────────────┘   │  MobileCLIP Text Enc. │
              │                    │  Query → [512]         │
              └──────┬─────────────┘
                     │  img_feats [N,512]  +  text_feat [512]
                     ▼
          ┌──────────────────────┐
          │   Reasoning Module   │  ← < 2 ms  (< 1% of total)
          │  FiLM  ──OR──  GGNN │
          └──────────┬───────────┘
                     │  score [N] × YOLO_conf [N]
                     ▼
             Top-ranked object
             + bounding box
```

**MobileCLIP-S1** (FastViT-based, 84.97 M shared parameters) is the throughput bottleneck: 71–95% of wall-clock time is spent encoding object crops. The reasoning modules together account for less than 2% of total latency.

**Training details.** Both reasoning modules are trained end-to-end on COCO-Tasks training annotations using ground-truth boxes (detection confidence = 1.0), Adam optimizer, learning rate 1 × 10⁻³, 3 epochs, binary cross-entropy loss. MobileCLIP and YOLOv8n weights are frozen throughout.

---

## 2. Architecture Comparison: GGNN vs. FiLM

| Property | GGNN | FiLM |
|---|---|---|
| Input to reasoner | `[img ‖ text]` fused per object | `img_feats`, `text_feat` separately |
| Core operation | GRU message passing (T = 3 steps) | γ ⊙ img + β  (element-wise) |
| Scene context | Yes — objects communicate via graph | No — objects scored independently |
| Parameters | 854,529 | 690,177 |
| Reasoning latency (GPU T4) | 2.28 ms | 1.47 ms |
| mAP@0.5 (14-task mean) | 0.2680 | **0.3015** |
| Tasks won (of 14) | 1 | **13** |

**GGNN** models relational context between objects explicitly through weighted message passing — in principle, knowing that a "bottle" and a "corkscrew" co-occur should raise the score of both. In practice, the COCO-Tasks annotations label objects in isolation, so the graph structure provides no training signal. MobileCLIP's contrastive pre-training already encodes semantic alignment between image regions and text, making GGNN's extra capacity redundant.

**FiLM** leverages this pre-trained alignment directly: the (γ, β) pair produced from the text embedding acts as a differentiable query filter applied element-wise to each image feature. This is efficient, interpretable, and fully parallelisable — no iterative GRU steps are needed.

**Conclusion:** FiLM is the preferred model for deployment.

---

## 3. Performance Results

### 3.1 Accuracy (mAP@0.5, COCO-Tasks test split)

| Task | Description | GGNN | FiLM |
|:---:|---|:---:|:---:|
| 1 | Step on something to reach a shelf | 0.3099 | 0.3215 |
| 2 | Sit comfortably | 0.3128 | 0.3125 |
| 3 | Place flowers in something | 0.3197 | 0.3689 |
| 5 | Water a plant | 0.3723 | 0.4021 |
| 7 | Dig a hole | 0.3841 | 0.3870 |
| 8 | Open a bottle of beer | 0.0644 | 0.1402 |
| 10 | Serve wine | 0.3553 | 0.4039 |
| 12 | Smear butter | 0.1149 | 0.2140 |
| 13 | Extinguish fire | 0.3848 | 0.4221 |
| **Mean** | | **0.2680** | **0.3015** |

FiLM's 0.3015 mAP@0.5 matches the original paper's 0.3061 (which used a 60 M parameter ResNet-101 encoder), demonstrating that MobileCLIP-S1 (85 M parameters, ~6× fewer FLOPs) closes the gap with better pre-training.

### 3.2 Latency Breakdown (CPU — AMD Ryzen 7 7840HS, 16 threads, FP32)

| Stage | Mean (ms) | Share |
|---|:---:|:---:|
| YOLOv8n detection | 29 | 5% |
| MobileCLIP image encoding | 620 | **95%** |
| FiLM reasoning | < 1 | < 1% |
| **Total** | **649** | **1.5 FPS** |

---

## 4. Hardware Implementation

### 4.1 CPU Inference Optimizations (Implemented)

Three software optimizations were benchmarked on the CPU pipeline without any model changes:

| Configuration | Total latency | FPS | Speedup |
|---|:---:|:---:|:---:|
| Baseline (FP32, all crops) | 649 ms | 1.5 | 1.0× |
| Confidence pre-filter (≥ 0.35) | 393 ms | 2.5 | 1.65× |
| Top-5 crop cap | 325 ms | 3.1 | 2.1× |
| **Both combined** | **271 ms** | **3.7** | **2.4×** |

The confidence pre-filter skips YOLO detections the detector itself is uncertain about (conf < 0.35), which are unlikely to be task-relevant anyway. The crop cap limits MobileCLIP encoding to the 5 most confident objects. Both are zero-cost at inference: no retraining required.

### 4.2 INT8 Quantization (Implemented — CPU Result Negative)

Static INT8 quantization (ONNX Runtime, QOperator format, per-tensor) was applied to the MobileCLIP-S1 visual encoder:

- **Model size:** 89.4 MB → 23.6 MB (3.8× compression) ✓  
- **CPU latency:** 649 ms → 804 ms (**1.24× slower**) ✗

The slowdown has three root causes:
1. **Memory-bound depthwise convolutions.** FastViT's depthwise conv performs only 9 multiplications per output pixel — the bottleneck is memory bandwidth, not compute. INT8 halves weight bandwidth but adds Q/DQ node overhead that exceeds the saving.
2. **VNNI not amortised.** The Ryzen 7840HS has AVX-512 VNNI (`vpdpbusd`), but VNNI requires ≥ 4-element reduction loops; depthwise conv's 9-element loop cannot fill VNNI pipelines efficiently.
3. **Per-tensor quantization forced.** FastViT's rank-1 layer-scale weights cannot be per-channel quantized, preventing the INT8×UINT8 columnar pattern that QLinearConv kernels are optimised for.

The INT8 model is **correctly quantized and FPGA-ready** — the limitation is x86 CPU execution, not the quantization itself.

### 4.3 Planned Improvements (CPU — Not Yet Implemented)

- `torch.jit.freeze` — folds BatchNorm into Conv at trace time; estimated 10–15% further reduction.
- Thread count tuning — 8-thread vs. 16-thread sweep for short-duration depthwise ops; estimated 5–10%.
- I-ViT integer-only ViT quantization (Shiftmax + integer GELU) — targets 3–5× speedup; requires custom ONNX operators.

---

## 5. FPGA Deployment Roadmap

The CPU analysis quantitatively motivates FPGA deployment. The two bottlenecks on CPU — memory bandwidth for INT8 depthwise convolutions, and VNNI pipeline under-utilisation — are precisely what a custom FPGA datapath eliminates.

**Target hardware:** Genesys-2 (Xilinx Kintex-7 XC7K325T) + PYNQ runtime

| Component | FPGA advantage |
|---|---|
| INT8 MAC array | 8-bit multiplier uses ~4× fewer LUTs than FP32; same budget = 4× more parallel MACs/cycle |
| On-chip weight storage | 23.6 MB INT8 model fits partially in 31.5 Mb BRAM + URAM, eliminating DDR4 bandwidth wall |
| Depthwise+pointwise fusion | Single pipeline eliminates off-chip intermediate tensors between fused layers |

**Deployment path:**
1. Quantize with Vitis AI Quantizer (INT8 calibration) → `.xmodel`
2. Deploy YOLOv8n + MobileCLIP-S1 on the DPU (Deep Processing Unit) overlay
3. FiLM reasoner in Python/numpy on ARM PS (< 1 ms, negligible)
4. Custom HLS block for FastViT multi-head self-attention (not DPU-native)

**Projected throughput:** 9–15 FPS (6–10× over FP32 CPU baseline), based on MobileNetV2 benchmarks on Xilinx Zynq with Vitis AI DPU achieving 5.6× speedup over CPU at INT8.

**Next steps:**
- Benchmark YOLOv8n INT8 ONNX on DPU (`.xmodel` compile + PYNQ deploy)
- Profile FastViT attention layers separately; write HLS `hls::stream` datapath
- Evaluate Degree-Quant for GGNN INT8 if graph reasoning is revisited
- Measure end-to-end FPS on Genesys-2 with combined YOLO + MobileCLIP INT8 on DPU

---

## 6. Conclusion

FiLM outperforms GGNN on every meaningful metric: accuracy (0.3015 vs. 0.2680 mAP@0.5), parameter count (690 K vs. 854 K), and reasoning speed (1.47 vs. 2.28 ms). Software heuristics alone improve CPU throughput 2.4× without retraining. INT8 quantization compresses the model 3.8× and produces an FPGA-deployable artifact, though it cannot improve CPU performance due to architectural mismatches in FastViT's depthwise convolution pattern. The Genesys-2 FPGA, with its custom INT8 MAC array and on-chip BRAM storage, directly addresses both limitations and is projected to deliver 9–15 FPS — sufficient for real-time assistive robotics applications.

---

*Pipeline code: [github.com/SasithIM/COCO-on-GGNN-vs-FiLM](https://github.com/SasithIM/COCO-on-GGNN-vs-FiLM)*  
*Models trained on Kaggle (T4 GPU) using COCO 2014 + COCO-Tasks annotations.*

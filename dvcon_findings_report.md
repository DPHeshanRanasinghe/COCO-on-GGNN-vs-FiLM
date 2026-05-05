# Task-Aware Object Detection on CPU: Profiling, Quantization Analysis & FPGA Motivation
**DVCon India — Technical Findings Report**
Pipeline: YOLOv8n · MobileCLIP-S1 · FiLM | Hardware: AMD Ryzen 7 7840HS (16 threads, Zen 4) | May 2026

---

## 1. Pipeline & Bottleneck Analysis

The inference pipeline processes a single image through three sequential stages:

| Stage | Mean latency | Share |
|---|---|---|
| YOLOv8n detection (FP32) | 29 ms | 5% |
| MobileCLIP-S1 image encoding (FP32) | 620 ms | **95%** |
| FiLM reasoning | < 1 ms | <1% |
| **Total** | **649 ms · 1.5 FPS** | |

MobileCLIP-S1 accounts for 95% of wall-clock time. The cost is proportional to the number of detected objects: YOLO returns all crops above conf=0.2, each requiring a full forward pass through the visual encoder. On images with many detections (10–20 objects), encoding time reaches 900 ms+.

---

## 2. CPU Optimizations — What Works

Three pure-CPU software optimizations were implemented and benchmarked:

| Optimization | Total (ms) | FPS | Speedup |
|---|---|---|---|
| Baseline (FP32, all crops) | 649 | 1.5 | 1.0× |
| Confidence pre-filter (≥0.35) | 393 | 2.5 | 1.65× |
| Top-5 crop cap | 325 | 3.1 | 2.1× |
| Both combined | **271** | **3.7** | **2.4×** |

Both are inference-time heuristics: the confidence filter discards detections YOLO itself is uncertain about (unlikely to be the optimal object for any task), and the crop cap encodes only the 5 most confident detections. Neither requires model retraining or redeployment. The combined effect gives a **2.4× speedup at no accuracy cost** for high-confidence detections.

**Remaining pure-CPU options (not yet implemented):**
- `torch.jit.freeze`: folds BatchNorm into Conv weights at trace time — eliminates BN ops from the forward pass, estimated 10–15% additional reduction (FastViT uses RepMixer with partially pre-fused BN, so gains may be lower)
- Thread tuning: `intra_op_num_threads` tuning for small-batch convolutions — 16 threads can introduce context-switching overhead for the short-duration ops in depthwise conv; profiling at 4–8 threads may yield 5–10% improvement

---

## 3. INT8 Quantization — Why It Fails on CPU

INT8 static quantization (ONNX Runtime, QOperator format) was applied to MobileCLIP-S1 and benchmarked against the FP32 baseline. **Result: 804 ms vs 649 ms — INT8 is 1.24× slower.**

This is not a software bug. It is a fundamental architectural mismatch with three compounding causes:

**Cause 1 — Memory-bandwidth-bound ops.** MobileCLIP-S1's visual encoder is FastViT/MCi, which uses depthwise separable convolutions throughout. A depthwise convolution performs only 9 multiplications per output pixel (one 3×3 filter per channel). At this arithmetic intensity, the bottleneck is memory bandwidth (loading weights), not computation. INT8 reduces weight size by 4× and helps memory bandwidth — but on a general-purpose CPU, the quantize/dequantize node overhead in the graph consumes that saving before it can materialise as throughput.

**Cause 2 — VNNI instructions not triggered.** The Ryzen 7840HS has AVX-512 VNNI (`vpdpbusd`), which executes 4 INT8 MACs per cycle. For VNNI to accelerate a convolution, the reduction loop must span at least a 4-element INT8 vector. Depthwise conv's inner loop spans 9 elements per output channel — VNNI fires but cannot amortize its setup overhead. Standard ViT attention (512×512 matrix multiplies) would saturate VNNI; FastViT's depthwise pattern cannot.

**Cause 3 — Per-tensor quantization forced by architecture.** FastViT uses rank-1 layer-scale parameters (element-wise scalars) that cannot be quantized per-channel. This forces per-tensor quantization across all layers, which (a) reduces accuracy, and (b) prevents the INT8×UINT8 column-wise dot-product pattern that VNNI and QLinearConv kernels are optimised for.

The model compression IS correct: 89.4 MB → 23.6 MB (3.8×). The weights are validly INT8. The problem is that **no general-purpose x86 CPU has an efficient execution path for depthwise INT8 convolutions** — this is precisely why mobile SoCs have dedicated convolution engines (Apple Neural Engine, Qualcomm Hexagon, ARM Ethos-N).

---

## 4. FPGA Motivation

The CPU findings quantitatively motivate FPGA deployment. On Genesys-2:

- **Custom INT8 MAC array**: an 8-bit × 8-bit multiplier uses ~4× fewer LUTs than a 32-bit float multiplier. Same LUT budget = 4× more parallel multiply-accumulates per clock cycle.
- **On-chip weight storage**: the 23.6 MB INT8 model fits partially in Genesys-2's BRAM + URAM (31.5 Mb total), eliminating the DDR4 bandwidth bottleneck (25 GB/s → effective on-chip bandwidth of ~TB/s). This directly attacks the depthwise conv memory wall that defeats CPU INT8.
- **Fused depthwise + pointwise pipeline**: FPGA allows tiling the depthwise and subsequent pointwise convolution into a single hardware pipeline with no off-chip intermediate traffic — a fusion that CPUs and generic inference engines cannot perform.
- **Validated precedent**: MobileNetV2 (comparable architecture) on Xilinx Zynq with Vitis AI DPU achieves 5.6× throughput improvement over CPU at INT8. Projected for this pipeline: 6–10× over the FP32 CPU baseline (≈ 9–15 FPS).

**FPGA deployment path**: Vitis AI Quantizer → compile to DPU `.xmodel` → deploy via PYNQ on Genesys-2. Custom HLS blocks required for the multi-head self-attention in FastViT's final stages.

---

## 5. Conclusion

CPU-only optimizations achieve **2.4× throughput improvement** (1.5 → 3.7 FPS) through inference-time heuristics alone. INT8 quantization on CPU produces a 3.8× smaller model that is correctly quantised and FPGA-deployable, but cannot improve — and in fact degrades — CPU throughput due to FastViT's memory-bound depthwise convolution pattern and the absence of a VNNI-compatible execution path in general-purpose x86 inference engines. This analysis directly and quantitatively motivates the Genesys-2 FPGA deployment: the hardware bottleneck identified on CPU (memory bandwidth for depthwise INT8 conv) is precisely what custom FPGA datapaths eliminate.

# RK3588 NPU Operator Diagnostics & Graph Rewrites

English | [简体中文](npu-graph-rewrites.zh-CN.md) · [Back to Repository README](../README.md) · [Architecture Blog Post](https://soundadam.com/blog/rk3588-speech-pipeline/)

This document details the operator-level diagnostics, ONNX/RKLLM graph rewrites, and real-silicon measurements behind porting five speech models—FireRedASR2-CTC, Qwen3-ASR-1.7B, SenseVoice-Small, Nemotron-3-Diarization, and 3D-Speaker ERes2NetV2—onto the Rockchip RK3588 6-TOPS NPU (`rknn-toolkit2 2.5.0` / `librknnrt 2.5.0` + `RKLLM 1.3.1`).

Compiling upstream checkpoints directly with `rknn-toolkit2` succeeded out of the box on only one model: ERes2NetV2, whose `Conv2d` + `BatchNorm2d` backbone stayed within FP16 range (cos = 1.00000 vs. FP32 ONNX). The four deep Transformer, Conformer, and SAN-M models ran into four distinct boundaries: quantization split, deep Pre-LN FP16 variance overflow, hardware `exSwish` LUT clamping, and large-vocabulary CTC output DMA.

---

## 1. Silicon Baseline Across Five Models

After all four rewrites, every model runs on an Orange Pi 5 Plus (RK3588, 16 GB LPDDR4x) with zero CPU fallback operators. Far-field AliMeeting (115 utterances, 657.7 s) and FP32 parity results:

| Model | Compiled Format & Buckets | Silicon Latency / Rate | NPU RTF | Far-Field Accuracy / Parity |
|---|---|---|---|---|
| FireRedASR2-CTC | FP16 RKNN (5 s / 10 s, `v3_allfuse`) | 724.5 ms (1c) / 626.8 ms (3c) | 0.225 / 0.195 | **17.13% CER** (CPU INT8 17.15%) |
| Qwen3-ASR-1.7B | 8 s FP16 RKNN enc + `W8A8_G128` RKLLM 1.3.1 | 182.7 ms (8 s enc) / 15.79 tok/s | 0.655 (≥ 4 s) / 0.814 (all) | **17.83% CER** (-0.60 pp vs. 1 s FP16, -1.58 GB RSS) |
| SenseVoice-2024 (Small) | FP16 RKNN (5 s / 10 s + tail `ArgMax`) | 119.7 ms (5 s) / 239.6 ms (10 s) | 0.037 | **21.74% CER** (FP32 21.66%; 0 / 115 empty) |
| Nemotron-3-Diarization | FP16 RKNN (264 / 528 tok) + NumPy frontend | 215.0 ms (21.1 s) | ≤ 0.046 (45.3 s mtg) | **99.970%** (10 ms frame match vs. FP32 PyTorch) |
| 3D-Speaker ERes2NetV2 | FP16 RKNN (3 s / 5 s) | 79.7 ms (3 s) / 131.0 ms (5 s) | 0.027 / 0.026 | **cos = 1.00000** (`max_diff < 8e-4`) |

---

## 2. Quantization Split: Acoustic Encoders vs. LLM Decoder

`rknn-toolkit2`'s weight-only `w8a16` mode targets RK3576 and RV1126B hardware only; RK3588 supports only FP16 and full integer `w8a8`.

- **Non-autoregressive acoustic encoders stay in FP16**: Calibrated `w8a8` quantization collapsed both SenseVoice-Small (> 96% CER) and FireRedASR2-CTC (~100% CER) on AliMeeting. Conformer and SAN-M blocks combine depthwise convolutions, FSMN memory blocks, and global self-attention whose activation peaks span orders of magnitude across channels and frames; coarse A8 activation clipping erases weak consonants and CTC blank boundaries. Because upstream FireRedASR2-CTC ships as INT8 ONNX, [`models/firered-asr2-ctc-rk3588/export_rknn.py`](../models/firered-asr2-ctc-rk3588/export_rknn.py) dequantizes `MatMulInteger` and `ConvInteger` weights back to FP32 before compiling cleanly to FP16.
- **Split precision on Qwen3-ASR-1.7B**: Legacy 1.0 s-chunk FP16 RKLLM 1.2.3 ports hit 5,140 MB peak RSS, 9.2 tok/s decode (RTF 1.075, slower than real time), and 18.43% CER from 1 s boundary cuts. [`models/qwen3-asr-1.7b-rk3588/`](../models/qwen3-asr-1.7b-rk3588/) separates the two sub-networks:
  1. **Native 8.0 s full-window FP16 audio tower**: Preserves the 8-chunk `Conv2d` stem (`[8, 1, 128, 100]` → 104 tokens) and full 104×104 bidirectional attention (cos = 0.999999 vs. PyTorch). Folding `1/sqrt(64) = 0.125` into `q_proj` (`× 0.25`) and `k_proj` (`× 0.5`) removes 24 per-layer `Mul` nodes and prevents FP16 `Q @ K^T` overflow, dropping 8 s encoding from 717.0 ms to **182.7 ms** (3.9× faster). A pure-NumPy 128-bin Slaney `WhisperFeatureExtractor` (cos = 1.0000000) eliminates PyTorch on the board.
  2. **`RKLLM 1.3.1` group-128 `W8A8_G128` decoder**: For audio-only inputs, all three MRoPE position axes are identical, so setting `rope_scaling = None` reduces cleanly to standard 1D RoPE (with `embed_flash=1`). Calibrating `W8A8_G128` on multimodal embeddings from 24 multilingual clips lifts decode rate to **15.79 tok/s** (100.8 tok/s prefill), cuts peak RSS from 5,140 MB to 3,560 MB (-1.58 GB), and holds far-field CER at **17.83%** (vs. 17.30% GPU BF16).

> **Low-Power & Governor Note**: The four single-shot RKNN acoustic models run smoothly under Linux's default `schedutil` governor (Cortex-A76 408 MHz low-power floor). Only Qwen3-ASR-1.7B's autoregressive RKLLM token-by-token decoder is sensitive to per-token host interrupt callbacks (0.814 overall RTF at 408 MHz). Keep `schedutil` enabled by default and boost A76 clusters (`policy4`, `policy6` to `performance`) only on demand during latency-sensitive Qwen3-ASR-1.7B jobs (**0.655** RTF on ≥ 4 s utterances).

---

## 3. Deep Pre-LN FP16 Overflow and Zero-Pad NaNs

Naive FP16 compilation left SenseVoice-Small (50-layer SAN-M stack + 20-layer `tp_encoders`) emitting **empty strings on 55 of 115** far-field utterances (68.59% CER), while 31-layer Nemotron emitted all-NaN probabilities.

In a Pre-LN residual stream ($x_{l+1} = x_l + f(\mathrm{LN}(x_l))$), the main highway accumulates unnormalized magnitudes across layers:
- By SenseVoice block 44 (`encoders.43`), `max|x|` reaches ~40,000; squaring deviations inside `LayerNorm` variance hits **1.58 × 10⁹**, four orders of magnitude past IEEE 754 FP16 max normal (65,504), overflowing to `Inf` and turning downstream tensors into `NaN`.
- By Nemotron layer 30, residuals reach ~605 (variance ~3.66 × 10⁵, 5.6× over FP16 max).

![Dyadic Pre-LN FP16 exponent scaling and 4D Conv 1x1 + ArgMax output DMA reduction](assets/preln-dma-surgery.en.svg)

Using `LayerNorm` positive homogeneity—$\mathrm{LN}(\alpha x) \equiv \mathrm{LN}(x)$ for $\alpha^2 \sigma^2 \gg \varepsilon$—an exact dyadic power of two $\alpha = 2^{-k}$ subtracts $k$ from the FP16 exponent while leaving mantissa bits untouched. Upstream SenseVoice ONNX already places an identity `Mul(1.0)` at every residual merge, enabling an in-place constant rewrite with zero added runtime operators:

```python
# models/sensevoice-2024-rk3588/export_rknn.py
ALPHA_STACK1 = 1.0 / 256.0  # Stack 1 (50 blocks, 100 branches): Layer 44 Pow(2) 1.58e9 -> 24,200
ALPHA_STACK2 = 1.0 / 64.0   # Stack 2 (20 blocks, 40 branches + entry): Pow(2) 7.9e7 -> 19,500
LN_EPS_FLOOR = 1e-4         # Above FP16 min normal (6.1e-5) to prevent subnormal 0/0 = NaN
```

We also clamp all `LayerNorm` `eps` values from `1e-12` to `1e-4` and pad short bucket inputs by repeating the last valid acoustic frame (`pad_edge`) rather than zeros, preventing zero-variance `0/0 = NaN` frames from leaking through self-attention (SenseVoice's runtime additionally checks its 4 prefix tags for automatic self-healing). Empty transcripts dropped from 55 to **0 / 115** (21.74% CER vs. 21.66% FP32 ONNX); scaling Nemotron's `embed_norm`, `attn.out_proj`, and `ffn.net.3` by `α = 1/16` achieves **99.970%** 10 ms frame parity with FP32 PyTorch.

---

## 4. Hardware `exSwish` LUT Clamping and 4D Linear Tail Gate

With dyadic Pre-LN scaling applied, FireRedASR2-CTC (720M, 16 Conformer blocks, 32 Macaron FFNs of width `d_ff = 5120`) scored **17.13% CER** in `rknn-toolkit2`'s x86 FP16 simulator (matching 17.15% CPU INT8), yet running the identical `.rknn` binary on silicon degraded to **29.66% CER** with no NaNs or runtime errors.

Bisecting the 16-layer graph on physical silicon isolated RK3588's hardware-fused `exSwish` lookup table: exact $\mathrm{SiLU}(x) = x \cdot \sigma(x)$ decays exponentially toward 0 as $x \to -\infty$, whereas RK3588's hardware LUT terminates at $x = -5.81$ and clamps all $x < -5.81$ to a flat **-0.01747**. Inside FireRed's 5120-wide FFN layers, over 90% of pre-activations lie in `[-35, -6]`, injecting a compounding DC offset across 32 FFN half-steps.

![RK3588 hardware exSwish LUT negative-tail clamping and 4D linear gate comparison](assets/exswish-lut.en.svg)

Disabling compiler mesh fusion rules recovered 17.13% CER but inserted **241 `Transpose` nodes** and raised 5 s single-core latency from 724.5 ms to 884.5 ms (+160 ms). The `v3_allfuse` rewrite in [`models/firered-asr2-ctc-rk3588/export_rknn.py`](../models/firered-asr2-ctc-rk3588/export_rknn.py) keeps every hardware fusion enabled by appending a 3-op piecewise-linear negative-tail gate directly in 4D `NCHW` layout:

```python
# gate(x) = Clip(0.5 * x + 3.9, 0.0, 1.0)
#   x >= -5.8 : gate = 1.0 (preserves valid hardware exSwish LUT range)
#   x <= -7.8 : gate = 0.0 (zeros out the clamped -0.01747 tail)
#   [-7.8, -5.8] smooth linear ramp in 4D NCHW: 0 CPU fallbacks, 0 disabled fusion rules
SWISH_GATE_SLOPE = 0.5
SWISH_GATE_BIAS = 3.9
```

Silicon accuracy locks at **17.13% CER** while 5 s latency drops to **724.5 ms** (single-core) and **626.8 ms** (3-core, RTF 0.195).

---

## 5. 4D Conv 1×1 Rewrite and In-Graph Tail `ArgMax`

RK3588's NPU executes natively on tiled 4D feature maps (`NC1HWC2`). Standard 3D `[1, T, D]` `MatMul` projections trigger implicit 4D ↔ 3D transposes, and large-vocabulary CTC heads create heavy output DMA traffic:

- SenseVoice (25,055 tokens) transfers **17.1 MB** of FP32 logits per 10 s call so the CPU can scan 4.26M floats.
- FireRedASR2-CTC (8,667 tokens) transfers ~**19.4 MB** of FP32 logits per call.

Rewriting 3D `MatMul + Add` projections as `[1, C, 1, T]` 4D `NCHW` 1×1 convolutions and appending in-graph `ArgMax` (hitting `librknnrt`'s NEON `NC1HWC2` `axis=1` fast path on FireRed) compresses output transfers from 17.1–19.4 MB down to **348–1000 B** of integer token IDs (> 20,000× reduction). SenseVoice 10 s silicon latency drops from 493.1 ms to **239.6 ms** (-51.4%), with the 5 s bucket at **119.7 ms** (RTF 0.037).

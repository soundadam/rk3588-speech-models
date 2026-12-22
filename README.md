# RK3588 Speech Models (`RKNN` & `RKLLM`)

English | [简体中文](README.zh-CN.md) · [NPU Graph Rewrites](docs/npu-graph-rewrites.md) · [Architecture Blog Post](https://soundadam.com/blog/rk3588-speech-pipeline/) · [ModelScope](https://modelscope.cn/profile/soundadam)

Production-verified speech processing models compiled for the **Rockchip RK3588 NPU** (6 TOPS total across 3 heterogeneous NPU cores), complete with reproducible graph-rewrite exporters, standalone zero-framework Python runtimes, and silicon benchmarks measured on an **Orange Pi 5 Plus (RK3588, 16 GB LPDDR4x)**.

## Model Matrix & Real-Silicon Benchmarks

ASR benchmarks are evaluated on 115 real far-field meeting utterances from AliMeeting (`657.7 s` total audio; `<= 10 s` subset: `371.7 s`). Speaker embedding and diarization benchmarks are verified directly against upstream FP32 ONNX/PyTorch references on RK3588 silicon.

| Package Directory | Task | Upstream Base | RK3588 Format & Buckets | RK3588 Latency | NPU RTF | Accuracy / Parity | Model License |
| :--- | :--- | :--- | :--- | ---: | ---: | :--- | :--- |
| [`models/firered-asr2-ctc-rk3588`](./models/firered-asr2-ctc-rk3588) | Bilingual ASR (`zh`/`en`) | `FireRedASR2-CTC` (~720M) | FP16 RKNN (`5 s` / `10 s`, `v3_allfuse`) | `724.5 ms` (`core2`)<br>`626.8 ms` (`3-core`) | `0.225`<br>`0.195` | **17.13% CER** (`15.47%` `<=10s`, matches INT8 ORT) | Apache-2.0 |
| [`models/qwen3-asr-1.7b-rk3588`](./models/qwen3-asr-1.7b-rk3588) | Multimodal LLM ASR | `Qwen/Qwen3-ASR-1.7B` (~2.0B) | `8 s` FP16 RKNN enc + `W8A8_G128` `RKLLM 1.3.1` | `182.7 ms` / 8s enc + `15.79 tok/s` LLM | `0.814` (`0.655` `>=4s`) | **17.83% CER** (`-0.60%` vs 1s-chunk FP16, `-1.58 GB` RSS) | Apache-2.0 |
| [`models/eres2netv2-zh-rk3588`](./models/eres2netv2-zh-rk3588) | Speaker Verification (`192-d`) | `3D-Speaker ERes2NetV2` | FP16 RKNN (`3 s` / `5 s`) | `79.7 ms` (`3 s`)<br>`131.0 ms` (`5 s`) | `0.027`<br>`0.026` | **`cos = 1.00000`** vs FP32 ONNX (`max_diff < 8e-4`) | Apache-2.0 |
| [`models/sensevoice-2024-rk3588`](./models/sensevoice-2024-rk3588) | Multilingual ASR + LID/SER/AED | `FunAudioLLM/SenseVoice-Small` | FP16-safe RKNN (`5 s` / `10 s` + ArgMax) | `119.7 ms` (`5 s`)<br>`239.6 ms` (`10 s`) | `0.037` | **21.74% CER** (`0 / 115` NaN empty vs `55 / 115` naive) | FunASR Model v1.1 (code: Apache-2.0) |
| [`models/nemotron-diar-streaming-rk3588`](./models/nemotron-diar-streaming-rk3588) | Streaming 8-Spk Diarization | `nvidia/Nemotron-3-Diarization` (official) | FP16 RKNN (`264` / `528` tok) + NumPy `frontend.npz` | `215 ms` (`21.1 s`) | `<= 0.046` | **99.970% 10 ms frame match** vs FP32 PyTorch | NVIDIA Open Model License |

## Pre-Compiled Weights on ModelScope

Pre-compiled `.rknn` and `.rkllm` binaries (verified against the SHA-256 digests in each package's `README.md`) are hosted on ModelScope under [`soundadam`](https://modelscope.cn/profile/soundadam):

| ModelScope Repository | Download Command |
| :--- | :--- |
| [`soundadam/firered-asr2-ctc-rk3588`](https://modelscope.cn/models/soundadam/firered-asr2-ctc-rk3588) | `modelscope download --model soundadam/firered-asr2-ctc-rk3588 --local_dir ./firered-asr2-ctc-rk3588` |
| [`soundadam/qwen3-asr-1.7b-rk3588`](https://modelscope.cn/models/soundadam/qwen3-asr-1.7b-rk3588) | `modelscope download --model soundadam/qwen3-asr-1.7b-rk3588 --local_dir ./qwen3-asr-1.7b-rk3588` |
| [`soundadam/eres2netv2-zh-rk3588`](https://modelscope.cn/models/soundadam/eres2netv2-zh-rk3588) | `modelscope download --model soundadam/eres2netv2-zh-rk3588 --local_dir ./eres2netv2-zh-rk3588` |
| [`soundadam/sensevoice-2024-rk3588`](https://modelscope.cn/models/soundadam/sensevoice-2024-rk3588) | `modelscope download --model soundadam/sensevoice-2024-rk3588 --local_dir ./sensevoice-2024-rk3588` |
| [`soundadam/nemotron-diar-streaming-rk3588`](https://modelscope.cn/models/soundadam/nemotron-diar-streaming-rk3588) | `modelscope download --model soundadam/nemotron-diar-streaming-rk3588 --local_dir ./nemotron-diar-streaming-rk3588` |

## Heterogeneous Multi-Core Pipeline Allocation on RK3588

The RK3588 SoC exposes three independent 2-TOPS NPU cores (`NPU_CORE_0`, `NPU_CORE_1`, `NPU_CORE_2`), four Cortex-A76 performance cores, and four Cortex-A55 efficiency cores. Because every RKNN package above runs cleanly on a single NPU core with minimal host CPU overhead, a complete multi-talker meeting pipeline executes concurrently without core contention:

| Hardware Unit | Concurrent Meeting Pipeline Role | Model Assigned | Memory / Throughput |
| :--- | :--- | :--- | :--- |
| **NPU Core 0** | Streaming 8-speaker diarization (`10 ms` frames, AOSC cache) | `nemotron-diar-streaming-rk3588` | ~220 MB NPU CMA, RTF `0.046` |
| **NPU Core 1** | 192-d speaker embedding & enrollment matching | `eres2netv2-zh-rk3588` | ~40 MB NPU CMA, `79.7 ms` / 3 s |
| **NPU Core 2** | High-accuracy bilingual Conformer-CTC transcription | `firered-asr2-ctc-rk3588` | ~1.43 GB NPU CMA, `724.5 ms` / 5 s |
| **Cortex-A55 / A76** | STFT / Kaldi Fbank extraction, AOSC cache update, CTC greedy decode | Pure NumPy + `kaldi-native-fbank` | `< 15%` of one CPU core |

In concurrent 3-core stress testing on an Orange Pi 5 Plus (simultaneous diarization + speaker verification + Conformer ASR across `Core 0`, `Core 1`, and `Core 2`), end-to-end wall-clock completion took **`2.80 s`** with zero thermal throttling or CMA allocation faults. For offline high-context LLM transcription, `qwen3-asr-1.7b-rk3588` binds all 3 NPU cores (`core012`) plus 4 Cortex-A76 cores (`3.56 GB` peak RSS).

## Four RK3588 Speech NPU Engineering Findings

Full operator diagnostics, ONNX/RKLLM graph-rewrite parameters, and silicon activation curves are documented in **[`docs/npu-graph-rewrites.md`](docs/npu-graph-rewrites.md)** ([中文版](docs/npu-graph-rewrites.zh-CN.md)).

1. **`w8a16` is unavailable on RK3588, and `w8a8` collapses non-autoregressive speech encoders**:
   `rknn-toolkit2` weight-only `w8a16` targets RK3576/RV1126B hardware only. On RK3588, calibrated `w8a8` INT8 quantization destroys dynamic range across Conformer-CTC (`FireRedASR2-CTC` -> `~100%` CER) and SAN-M (`SenseVoice-Small` -> `> 96%` CER). By contrast, `RKLLM 1.3.1` group-128 quantization (`W8A8_G128`) preserves autoregressive LLM decoder accuracy (`Qwen3-ASR-1.7B` -> `17.83%` CER vs `17.30%` BF16).
2. **Dyadic Pre-LN residual rescaling (`LN(2^-k * x) == LN(x)`) cures FP16 `Pow(2)` overflow at zero latency cost**:
   Deep Pre-LN speech encoders accumulate unnormalized residual magnitudes (`~40,000` in SenseVoice block 44 -> `Pow(2) = 1.58 x 10^9`; `~605` in Nemotron layer 30 -> `Var = 3.66 x 10^5`), overflowing IEEE FP16 (`65,504`) into `NaN`. Scaling residual producers or existing unit `Mul(1.0)` branches by exact powers of two (`1/256`, `1/64`, `1/16`), raising LayerNorm `eps` to `1e-4`, and edge-padding short utterances (`pad_edge`) completely eliminates FP16 overflow without adding runtime operators.
3. **RK3588 hardware `exSwish` LUT clamps `x < -5.81` to a flat `-0.01747`**:
   In `FireRedASR2-CTC`'s 5120-d FFN blocks, >90% of pre-activations lie in `[-35, -6]`. Hardware LUT truncation accumulates a DC bias across 16 Conformer blocks, degrading CER from `17.13%` to `29.66%`. Multiplying `Swish(x)` by `Clip(0.5 * x + 3.9, 0.0, 1.0)` directly in 4D NCHW suppresses the flat tail without disabling compiler graph-fusion rules.
4. **4D NCHW `Conv1x1` projections + fused tail `ArgMax` remove logits DMA bottlenecks**:
   Converting 3D `MatMul` FFN/CTC heads to 4D NCHW `Conv1x1` and fusing tail `ArgMax` cuts per-call output transfers from `17–19 MB` float32 logits to `< 1 KB` token IDs (`18–36%` lower end-to-end latency).

## Repository Layout

```text
rk3588-speech-models/
├── LICENSE                                      # Default repository code license (Apache-2.0)
├── pyproject.toml                               # Dev/test configuration (pytest, ruff, numpy)
├── docs/
│   ├── npu-graph-rewrites.md                    # Operator diagnostics & graph-rewrite guide (EN)
│   ├── npu-graph-rewrites.zh-CN.md              # Operator diagnostics & graph-rewrite guide (ZH)
│   └── assets/                                  # Pre-LN / DMA & exSwish LUT silicon charts
├── models/
│   ├── firered-asr2-ctc-rk3588/                 # FireRedASR2-CTC v3_allfuse (5s / 10s RKNN)
│   ├── qwen3-asr-1.7b-rk3588/                   # Qwen3-ASR-1.7B (8s FP16 RKNN + W8A8_G128 RKLLM 1.3.1)
│   ├── eres2netv2-zh-rk3588/                    # 3D-Speaker ERes2NetV2 (3s / 5s FP16 RKNN)
│   ├── sensevoice-2024-rk3588/                  # SenseVoice-2024 (5s / 10s FP16-safe + ArgMax RKNN)
│   └── nemotron-diar-streaming-rk3588/          # Official Nemotron-3-Diarization (264 / 528 RKNN + frontend.npz)
├── scripts/
│   └── stage_modelscope.py                      # Local ModelScope folder stager & SHA-256 verifier
└── tests/
    └── test_repo_integrity.py                   # Offline integrity, license, sidecar & DSP math tests
```

Each subdirectory under `models/` is a self-contained ModelScope repository card containing `README.md`, `configuration.json`, `LICENSE*`, `NOTICE`, standalone `infer_*.py` runtime, reproducible `export_*.py` compiler script, CMVN/calibration assets, and `sidecars/*.model.json`.

## Staging & Verifying ModelScope Packages

`scripts/stage_modelscope.py` assembles complete per-model release directories by combining the tracked Model Cards/scripts in `models/<slug>/` with compiled `.rknn` / `.rkllm` weights on your build workstation, verifying every binary byte size and SHA-256 digest before staging. **By default it operates purely locally and never uploads anything.**

```bash
# 1. Validate all tracked Model Cards, configs, sidecars, and licenses (no binary weights required):
python3 scripts/stage_modelscope.py --check-repo-only

# 2. Stage all 5 ModelScope folders locally from a compiled rknn-work directory (verifies SHA-256):
python3 scripts/stage_modelscope.py \
  --weights-root /path/to/rknn-work \
  --stage-dir ./dist/modelscope \
  --model all \
  --link-mode symlink

# 3. Optional upload (ONLY after manual review and explicit ModelScope authentication):
# python3 scripts/stage_modelscope.py --weights-root /path/to/rknn-work --stage-dir ./dist/modelscope --model all --upload --owner <your-modelscope-user> --visibility private
```

## Running Integrity & Math Tests

```bash
pytest -q
ruff check .
```

## Licensing Summary

- All conversion scripts, standalone RK3588 inference runtimes, and JSON metadata sidecars authored in this repository are licensed under the **[Apache License 2.0](./LICENSE)**.
- Each model package carries its verbatim upstream license and `NOTICE` file inside `models/<slug>/`:
  - `firered-asr2-ctc-rk3588`, `qwen3-asr-1.7b-rk3588`, `eres2netv2-zh-rk3588`: **Apache License 2.0**.
  - `sensevoice-2024-rk3588`: Weights under **FunASR Model Open Source License Agreement v1.1** (`MODEL_LICENSE`); scripts under Apache-2.0 (`LICENSE-CODE`).
  - `nemotron-diar-streaming-rk3588`: Direct FP16 RKNN export of official `nvidia/Nemotron-3-Diarization` under **NVIDIA Open Model License** (`NVIDIA-OPEN-MODEL-LICENSE.txt`); scripts under Apache-2.0 (`LICENSE-CODE`).

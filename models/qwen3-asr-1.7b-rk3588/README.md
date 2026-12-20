---
tasks:
- auto-speech-recognition
domain:
- audio
frameworks:
- other
backbone:
- qwen3
license: Apache License 2.0
language:
- zh
- en
- ja
- ko
- yue
tags:
- RK3588
- RKNN
- RKLLM
- Qwen3-ASR
- Multimodal
- ASR
- Edge-AI
---

# Qwen3-ASR-1.7B for RK3588 (`8s` FP16 RKNN Audio Encoder + `W8A8_G128` RKLLM 1.3.1)

Sub-real-time on-device deployment of [Qwen/Qwen3-ASR-1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B) (~2.0B total parameters: ~300M Whisper-style Conv+Transformer audio tower + 1.7B Qwen3 text decoder) for the Rockchip RK3588 NPU (`librknnrt 2.3.2+` + `librkllmrt 1.3.1`).

## Key Architectural Fixes Over 1s-Chunk FP16 Ports

Prior RK3588 ports of Qwen3-ASR slice audio into independent `1.0 s` (`100` mel frame) encoder calls and run the 1.7B decoder in FP16 on older `RKLLM 1.2.3`, causing severe boundary context loss, `> 5.1 GB` peak memory, and slower-than-real-time execution (`RTF 1.075`). This build addresses both bottlenecks:

1. **Native `8.0 s` (`n_window_infer = 800`) Static FP16 RKNN Audio Encoder (`qwen3_audio_8s_fp16.rknn`)**:
   - Preserves the upstream model's exact 8-chunk Conv2d stem (`[8, 1, 128, 100] -> 104` audio tokens) and full `104 x 104` bidirectional self-attention window (`cos = 0.999999` vs upstream PyTorch audio tower), eliminating 1 s boundary truncation (`-0.60%` absolute CER reduction on far-field meeting speech).
   - Folds attention scale `1/sqrt(64) = 0.125` directly into `q_proj (* 0.25)` and `k_proj (* 0.5)` weights/biases, eliminating 24 per-layer `Mul` tensors and preventing FP16 `Q @ K^T` overflow, while cutting 8 s audio encoding latency by **3.9x** (`717 ms -> 182.7 ms`).
2. **Calibrated `W8A8_G128` Group-Quantized `RKLLM 1.3.1` Decoder (`qwen3_asr_1.7b_w8a8_g128_ctx1024_c3.rkllm`)**:
   - Extracts `thinker.model` + `thinker.lm_head` with `rope_scaling = None` (Qwen3-ASR feeds identical 1D position IDs across all 3 MRoPE axes, which reduces identically to standard 1D RoPE) and quantizes with `W8A8_G128` (`group_size = 128`, `normal` algorithm) calibrated on 48 ASR prompts (`calib_asr.json`).
   - Shrinks decoder footprint from `3.4 GB` to `2.38 GiB`, lowers process peak RSS by **1.58 GB** (`5,140 MB -> 3,560 MB`, and lower with `embed_flash=1`), and raises decode speed from `9.2 tok/s` to **`15.79 tok/s`** (`100.8 tok/s` prefill).

## Real-Silicon Benchmarks (Orange Pi 5 Plus, RK3588 16 GB)

Evaluated on 115 real far-field meeting utterances from AliMeeting (`657.7 s` total audio):

| Configuration | Audio Encoder (per 8 s) | LLM Decode / Prefill | Peak RSS | Overall RTF (115 utts) | RTF (`>= 4 s` utts) | CER (115 utts) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Upstream PyTorch BF16 (GPU reference) | — | — | — | — | — | 17.30% |
| Community 1 s-chunk FP16 (`RKLLM 1.2.3`) | 717.0 ms | 9.2 tok/s / — | 5,140 MB | 1.075 | > 1.00 | 18.43% |
| Ours (`8 s` FP16 RKNN + `W8A8` per-channel) | 182.7 ms | 17.10 tok/s / 106.4 tok/s | 3,410 MB | 0.761 | 0.612 | 18.18% |
| **Ours (`8 s` FP16 RKNN + `W8A8_G128` RKLLM 1.3.1)** | **182.7 ms** | **15.79 tok/s / 100.8 tok/s** | **3,560 MB** | **0.814** | **0.655** | **17.83%** |

- Zero empty or failed utterances (`0 / 115`). `W8A8_G128` is shipped as the primary artifact because group-128 quantization recovers `0.35%` CER over per-channel `W8A8` while remaining comfortably faster than real time.

## Package Contents

| File | Size | SHA-256 | Description |
| :--- | ---: | :--- | :--- |
| `qwen3_audio_8s_fp16.rknn` | 647,121,388 B | `e719b9a037f48765e182e66d65ddc49ee5edc86a318038422222168cca7869f0` | Native 8.0 s FP16 audio tower (`[8,1,128,100] + [1,1,104,104] -> [1,104,2048]`) |
| `qwen3_asr_1.7b_w8a8_g128_ctx1024_c3.rkllm` | 2,555,883,308 B | `4a555204bae9ab63846fe75509dd0461003281ea276ec09824748eac8af23f09` | `RKLLM 1.3.1` `W8A8_G128` text decoder (`ctx=1024`, 3 NPU cores) |
| `preprocessor_config.json` | 305 B | — | 128-mel `WhisperFeatureExtractor` configuration |
| `chat_template.json` | 1,024 B | — | Upstream Qwen3-ASR multimodal chat template |
| `calib_asr.json` | 4,769 B | — | 48-prompt ASR calibration set used for `W8A8_G128` |
| `rkllm_binding.py` | — | — | `ctypes` binding for `librkllmrt.so` `v1.3.1` (`RKLLM_INPUT_MULTIMODAL`) |
| `infer_rk3588.py` | — | — | Standalone RK3588 CLI & Python API (`embed_flash=1` enabled by default) |
| `export_audio_rknn.py` / `export_llm_rkllm.py` | — | — | Reproducible PyTorch -> ONNX/RKNN and HF -> RKLLM build scripts |

## Quickstart on RK3588

### 1. Install Python dependencies & fetch official `librkllmrt.so` (`v1.3.1`)

`librkllmrt.so` is distributed by Rockchip in [`airockchip/rknn-llm`](https://github.com/airockchip/rknn-llm/tree/release-v1.3.1) and is not bundled in this repo:

```bash
pip install numpy soundfile transformers rknn-toolkit-lite2

curl -fL -o librkllmrt.so \
  https://raw.githubusercontent.com/airockchip/rknn-llm/release-v1.3.1/rkllm-runtime/Linux/librkllm_api/aarch64/librkllmrt.so
```

*(Note: `infer_rk3588.py` uses `transformers.WhisperFeatureExtractor` automatically when `transformers` is installed—matching the exact 115-utterance silicon benchmark—and includes a pure-NumPy 128-bin Slaney log-mel fallback via `--mel-backend numpy` for minimal containers.)*

### 2. Recommended RK3588 CPU/NPU frequency governor check

During NPU-heavy LLM decode, Linux `schedutil` on RK3588 can leave Cortex-A76 clusters (`policy4`, `policy6`) parked at `408 MHz`, adding ~35% CPU callback overhead. Pin A76 clusters to `performance` before benchmarking:

```bash
for p in /sys/devices/system/cpu/cpufreq/policy4 /sys/devices/system/cpu/cpufreq/policy6; do
  echo performance | sudo tee "$p/scaling_governor"
done
```

### 3. Run transcription

```bash
# Automatic language identification + transcription:
python3 infer_rk3588.py --model-dir . --wav sample_16k.wav

# Force target language (skips language prefix generation tokens):
python3 infer_rk3588.py --model-dir . --wav sample_16k.wav --language Chinese
```

Python API:

```python
import soundfile as sf
from infer_rk3588 import Qwen3AsrRK3588

wav, sr = sf.read("sample_16k.wav", dtype="float32")
engine = Qwen3AsrRK3588(".", force_language="Chinese", embed_flash=True)
print(engine.transcribe(wav, sr))
engine.close()
```

## Reproducing `.rknn` & `.rkllm` from `Qwen/Qwen3-ASR-1.7B`

On an x86-64 Linux workstation with `rknn-toolkit2` and `rkllm-toolkit==1.3.1`:

```bash
# 1. Export & compile 8.0 s FP16 audio encoder RKNN:
python3 export_audio_rknn.py \
  --model-path /path/to/Qwen3-ASR-1.7B \
  --onnx ./out/qwen3_audio_8s.onnx \
  --out-rknn ./out/qwen3_audio_8s_fp16.rknn

# 2. Extract Qwen3ForCausalLM text weights & quantize W8A8_G128 RKLLM:
python3 export_llm_rkllm.py \
  --model-path /path/to/Qwen3-ASR-1.7B \
  --calib ./calib_asr.json \
  --out-rkllm ./out/qwen3_asr_1.7b_w8a8_g128_ctx1024_c3.rkllm
```

## License & Attribution

Conversion/inference code and modified weights are distributed under the [Apache License 2.0](./LICENSE), derived from [Qwen/Qwen3-ASR-1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B) (Apache-2.0) by the Qwen Team, Alibaba Group. See [NOTICE](./NOTICE) for graph modification details and `librkllmrt.so` runtime terms.

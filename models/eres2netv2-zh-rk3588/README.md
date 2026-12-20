---
tasks:
- speaker-verification
domain:
- audio
frameworks:
- other
backbone:
- eres2netv2
license: Apache License 2.0
language:
- zh
tags:
- RK3588
- RKNN
- Speaker-Verification
- Speaker-Embedding
- ERes2NetV2
- 3D-Speaker
- Edge-AI
---

# 3D-Speaker ERes2NetV2 for RK3588 NPU (`3s` & `5s` FP16 Buckets)

Static-bucket FP16 RKNN builds (`3.0 s` and `5.0 s`) of Alibaba Speech Lab's [3D-Speaker ERes2NetV2](https://github.com/modelscope/3D-Speaker) (`iic/speech_eres2netv2_sv_zh-cn_16k-common`, 192-dimensional speaker embedding) compiled for the Rockchip RK3588 NPU.

## Design & Numerical Parity

ERes2NetV2 uses Conv2d + BatchNorm2d multi-scale feature extraction followed by attentive statistics pooling (mean + standard deviation across frames). Unlike deep Pre-LN Transformers, its internal activations remain well inside IEEE FP16 dynamic range without graph rewriting:

- Compiling static `[1, 300, 80]` and `[1, 500, 80]` shapes directly to RK3588 FP16 (`compress_weight=True`, `optimization_level=3`) achieves **bit-level lossless cosine similarity (`cos = 1.00000`)** against the upstream FP32 ONNX model on real speech utterances (`max_abs_diff < 8e-4` across 192 dimensions).
- Running on a single RK3588 NPU core (`core1`) takes `79.7 ms` (`3 s` bucket, RTF `0.027`) or `131.0 ms` (`5 s` bucket, RTF `0.026`), freeing Cortex-A76 CPU cores and the remaining two NPU cores for concurrent ASR and diarization.
- Utterances longer than `5.0 s` (e.g., 10–15 s speaker enrollment clips) are evaluated over 50%-overlapping `500`-frame windows with L2-normalized window averaging rather than truncating tail audio.

## Real-Silicon Benchmarks (Orange Pi 5 Plus, RK3588)

| Bucket File | Input Shape | Output Shape | Size | Single-Core Latency (`core1`) | NPU RTF | Cosine vs FP32 ONNX |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| `eres2netv2_3s_fp16.rknn` | `[1, 300, 80]` | `[1, 192]` | 38,974,956 B | **79.7 ms** | **0.027** | **1.00000** |
| `eres2netv2_5s_fp16.rknn` | `[1, 500, 80]` | `[1, 192]` | 39,865,644 B | **131.0 ms** | **0.026** | **1.00000** |

## Package Contents

| File | Size | SHA-256 | Description |
| :--- | ---: | :--- | :--- |
| `eres2netv2_3s_fp16.rknn` | 38,974,956 B | `a6eebe568813473f50cf9615defd35ff3b4a628e432856ffcddda428e1717f11` | 3.0 s static FP16 bucket (`T=300`) |
| `eres2netv2_5s_fp16.rknn` | 39,865,644 B | `61eab4695c492e160aca779cbdd5bd7de3b46bcc99f315884569ec02057fe15b` | 5.0 s static FP16 bucket (`T=500`) |
| `sidecars/3dspeaker_speech_eres2netv2_sv_zh-cn_16k-common.model.json` | 483 B | `4d509bc2ff4646c3391cfae06b16de1305104db550649e930174ab89a694b1fb` | 3 s bucket metadata sidecar |
| `sidecars/eres2netv2-5s.model.json` | 483 B | `ba09de8d801979e991ef37bc51268f6cfe32358d5bb5cef19466a07a81f2452f` | 5 s bucket metadata sidecar |
| `infer_rknn.py` | — | — | Standalone 192-d embedding & pairwise cosine CLI |
| `export_rknn.py` | — | — | Static ONNX specialization + `rknn-toolkit2` compiler |

## Quickstart on RK3588

```bash
pip install numpy soundfile kaldi-native-fbank rknn-toolkit-lite2

# Extract embeddings and compute pairwise cosine similarity between two utterances:
python3 infer_rknn.py --model-dir . --wav spk_a.wav spk_b.wav --core core1
```

Python API:

```python
import soundfile as sf
from infer_rknn import ERes2NetV2RknnEmbedder, cosine_similarity

emb = ERes2NetV2RknnEmbedder.from_dir(".", core="core1")
w1, sr1 = sf.read("enroll.wav", dtype="float32")
w2, sr2 = sf.read("test.wav", dtype="float32")
score = cosine_similarity(emb.embed(w1, sr1), emb.embed(w2, sr2))
print(f"cosine={score:.4f}")
emb.close()
```

### Preprocessing Contract

- **Amplitude scale**: Normalized float32 waveform in `[-1.0, 1.0]` (`scale = 1.0`—do **not** multiply by `32768.0`).
- **Features**: 80-dim Kaldi Fbank (`window_type="povey"`, `dither=0.0`, `snip_edges=True`), followed by **utterance-level mean subtraction** (`feats -= feats.mean(axis=0, keepdims=True)`).
- **Padding**: Zero-pad (`pad_zero`) to `300` or `500` frames after mean subtraction, then L2-normalize the `[192]` output vector.

## Reproducing `.rknn` from Upstream ONNX

```bash
python3 export_rknn.py \
  --src /path/to/3dspeaker_speech_eres2netv2_sv_zh-cn_16k-common.onnx \
  --out-dir ./out \
  --frames 300 500
```

## License & Attribution

Released under the [Apache License 2.0](./LICENSE). Upstream model weights and architecture originate from Alibaba Speech Lab [3D-Speaker](https://github.com/modelscope/3D-Speaker) and [k2-fsa/sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) (both Apache-2.0); see [NOTICE](./NOTICE).

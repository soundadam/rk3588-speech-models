---
tasks:
- auto-speech-recognition
domain:
- audio
frameworks:
- other
backbone:
- conformer
license: Apache License 2.0
language:
- zh
- en
tags:
- RK3588
- RKNN
- ASR
- FireRedASR2
- Conformer
- Edge-AI
---

# FireRedASR2-CTC for RK3588 NPU (`v3_allfuse`)

Static-bucket FP16 RKNN builds (`5 s` and `10 s`) of [FireRedASR2-CTC](https://github.com/FireRedTeam/FireRedASR2S) (`zh`/`en`, 16-layer Conformer-CTC, ~720M encoder parameters) compiled for the Rockchip RK3588 NPU (`rknn-toolkit2 2.5.0` / `librknnrt 2.5.0`).

## Why Naive RK3588 Export Fails

Compiling FireRedASR2-CTC directly to RK3588 FP16 (or `w8a8`) hits three hardware and numerical failure modes:

1. **RK3588 `exSwish` LUT negative-tail clamping**: The RK3588 NPU fused `exSwish` hardware lookup table clamps all inputs `x < -5.81` to a flat constant `-0.01747` instead of decaying smoothly to `0`. Across FireRed's 32 FFN `Swish` blocks (`d_ff = 5120`), over 90% of pre-activations lie in `[-35, -6]`. Accumulating that `-0.01747` bias across 16 Conformer layers shifts real-silicon CER on 115 AliMeeting far-field utterances from `17.13%` to `29.66%`.
2. **FP16 `exNorm` variance & attention score overflow**: Deep Conformer residual variance exceeds FP16 max (`65504`), producing `NaN` frames when unscaled.
3. **FFN layout & CTC head bandwidth overhead**: Keeping 3D `MatMul` FFN blocks and returning full `[1, T, 8667]` float32 logits transfers ~19.4 MB per utterance and triggers layout transposes.

## Graph Rewrites in `v3_allfuse` (`export_rknn.py`)

`export_rknn.py` transforms `sherpa-onnx-fire-red-asr2-ctc-zh_en-int8-2026-02-25/model.int8.onnx` into an FP16-safe static NPU graph with zero CPU fallback operators:

1. **INT8-to-FP32 dequantization**: Restores `MatMulInteger` / `ConvInteger` (`+ DynamicQuantizeLinear`) to floating-point weights before RKNN FP16 weight compression (`w8a8` collapses Conformer-CTC CER to ~100%; `w8a16` is unsupported on RK3588).
2. **Power-of-2 Pre-LN rescaling (`LN(s * x) == LN(x)`)**: Applies exact dyadic scales across all 16 blocks (128 LayerNorms and depthwise convolutions), simplifies 32 FFN half-step residuals, raises LayerNorm `eps` to `1e-4`, and folds `1/sqrt(64)` into `Q`, `K`, and `pos_bias`.
3. **4D NCHW `Conv1x1` FFN + `NC1HWC2` `ArgMax(axis=1)`**: Converts all 32 FFN `MatMul + Add` projections and the `1280 -> 8667` `ctc_lo` projection into 4D NCHW `1x1` convolutions, ending with `ArgMax(axis=1)` on `librknnrt`'s vectorized NEON path (`[1, T_out]` token IDs, ~500–1000 B output).
4. **4D NPU piecewise-linear Swish tail gate**: Multiplies each FFN `Swish(x)` by `Clip(0.5 * x + 3.9, 0.0, 1.0)` (`1.0` for `x >= -5.8`, `0.0` for `x <= -7.8`) directly in 4D NCHW without disabling `rknn-toolkit2` mesh fusion rules—eliminating the +241 `Transpose` nodes and 160–205 ms penalty of rule-disabled workarounds.

## Real-Silicon Benchmarks (Orange Pi 5 Plus, RK3588)

Evaluated on 115 real far-field meeting utterances from AliMeeting (`657.7 s` total audio; `<= 10 s` subset: `371.7 s`):

| Build / Backend | Hardware Allocation | Mean Latency (5 s bucket) | NPU RTF (5 s) | CER (115 utts) | CER (<= 10 s) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `sherpa-onnx` INT8 (`model.int8.onnx`) | 4x Cortex-A76 CPU | — | 0.219 (CPU) | 17.15% | 15.49% |
| RKNN FP16 (naive, Pre-LN scaled only) | RK3588 NPU (Core 0+1+2) | 987.3 ms | 0.307 | 29.66% | 27.32% |
| RKNN FP16 (`v2 swishfix`, fusion rules off) | RK3588 NPU (1x Core 2) | 884.5 ms | 0.275 | 17.13% | 15.47% |
| **RKNN FP16 (`v3_allfuse`, single core)** | **RK3588 NPU (1x Core 2)** | **724.5 ms** | **0.225** | **17.13%** | **15.47%** |
| **RKNN FP16 (`v3_allfuse`, 3-core)** | **RK3588 NPU (Core 0+1+2)** | **626.8 ms** | **0.195** | **17.13%** | **15.47%** |

- Running on a single NPU core (`core2`) leaves `core0` and `core1` free for concurrent speaker diarization, speaker verification, or speech enhancement while drawing < 5% of one Cortex-A55 core.
- `10 s` bucket (`T=1000`, `firered_v3_10s_allfuse.rknn`) latency: `1453.0 ms` (`core2`) / `1258.5 ms` (`core012`).

## Package Contents

| File | Size | SHA-256 | Description |
| :--- | ---: | :--- | :--- |
| `firered_v3_5s_allfuse.rknn` | 1,433,474,540 B | `2474cd493af3b5a73031a1c087edbac64519c659b502c9ff27c4e74a98bd0f66` | 5.0 s static bucket (`[1, 500, 80] -> [1, 125]`) |
| `firered_v3_10s_allfuse.rknn` | 1,458,719,853 B | `2f5e5a7c634af904e216abf5533e62da8884d82c1b13676ce3d5e8dc069d2231` | 10.0 s static bucket (`[1, 1000, 80] -> [1, 250]`) |
| `tokens.txt` | 79,172 B | `1bc613de2112d257e61a349c3e72d1b1a9cf19c33d3ca954197ad2171e5ea07b` | 8,667-entry Mandarin/English CTC token table |
| `cmvn.json` | 3,261 B | `cd58790d7f25d086b3092d41bce7af0cad45ea0cd75d3541ce429dd66e75b7e6` | 80-dim global Fbank `mean` and `inv_stddev` |
| `sidecars/*.model.json` | 865 B / 837 B | `b3ed72dc...` / `2b918afd...` | Bucket metadata sidecars (`wmic-model-sidecar.v1`) |
| `infer_rknn.py` | — | — | Standalone `RKNNLite` + `kaldi-native-fbank` CLI & Python class |
| `export_rknn.py` | — | — | End-to-end ONNX rewrite + `rknn-toolkit2` compiler |

## Quickstart on RK3588

Install runtime dependencies (Python <= 3.12 with Rockchip `librknnrt.so` >= 2.3.2 installed on the board):

```bash
pip install numpy soundfile kaldi-native-fbank rknn-toolkit-lite2
```

Run standalone transcription (automatically routes `<= 5 s` audio to the 5 s bucket, `5–10 s` to the 10 s bucket, and splits `> 10 s` audio into balanced chunks):

```bash
python3 infer_rknn.py --model-dir . --wav sample_16k.wav --core core2
```

Python API:

```python
import soundfile as sf
from infer_rknn import FireRedRknnASR

wav, sr = sf.read("sample_16k.wav", dtype="float32")
asr = FireRedRknnASR.from_dir(".", core="core2")
print(asr.transcribe(wav, sr))
asr.close()
```

### Preprocessing Contract

- **Audio**: 16 kHz mono PCM scaled to int16 amplitude (`wav_f32 * 32768.0`).
- **Features**: 80-dim Kaldi Fbank (`window_type="povey"`, `dither=0.0`, `snip_edges=True`), normalized by `(fbank - mean) * inv_stddev` from `cmvn.json`.
- **Padding**: Repeat the last valid frame (`pad_edge`) up to bucket length (`500` or `1000`). Do **not** zero-pad; zero frames trigger `0/0` NaNs in FP16 LayerNorm.
- **Valid output length**: `max(1, (min(num_fbank_frames, bucket_frames) - 1) // 4)`.

## Reproducing `.rknn` from Upstream ONNX

On an x86-64 Linux host with `rknn-toolkit2==2.5.0`, `onnx`, and `numpy`:

```bash
python3 export_rknn.py \
  --src /path/to/sherpa-onnx-fire-red-asr2-ctc-zh_en-int8-2026-02-25/model.int8.onnx \
  --out-dir ./out_v3 \
  --frames 500 1000
```

## License & Attribution

Released under the [Apache License 2.0](./LICENSE). Upstream model weights and architecture originate from [FireRedTeam/FireRedASR2S](https://github.com/FireRedTeam/FireRedASR2S) and [k2-fsa/sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) (both Apache-2.0); see [NOTICE](./NOTICE) for graph modification details.

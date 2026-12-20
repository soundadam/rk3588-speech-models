---
tasks:
- auto-speech-recognition
domain:
- audio
frameworks:
- other
backbone:
- san-m
license: other
language:
- zh
- en
- ja
- ko
- yue
tags:
- RK3588
- RKNN
- ASR
- SenseVoice
- Multilingual
- SER
- Edge-AI
---

# SenseVoice-2024 (`SenseVoice-Small`) for RK3588 NPU (`5s` & `10s` FP16-Safe Buckets)

FP16-safe static RKNN builds (`5.0 s` and `10.0 s`) of [FunAudioLLM/SenseVoice-Small](https://github.com/FunAudioLLM/SenseVoice) (`2024-07-17`, ~234M parameters; multilingual `zh`/`en`/`ja`/`ko`/`yue` ASR + Language ID + Speech Emotion Recognition + Audio Event Detection) compiled for the Rockchip RK3588 NPU.

## Why Naive RK3588 Compilation Produces 50% Empty Outputs

Compiling stock `SenseVoice-Small` ONNX directly to RK3588 FP16 (or `w8a8`) fails severely on real speech:

- **Layer-44 FP16 `Pow(2)` overflow**: SenseVoice uses a 50-layer Pre-LN SAN-M encoder (`encoders0.0` + `encoders.0..48`) followed by a 20-layer parallel SAN-M stack (`tp_encoders.0..19`). By block 44 (`encoders.43`), unnormalized residual stream magnitudes reach `~40,000`. Squaring those activations inside LayerNorm variance (`Pow(x - mean, 2)`) reaches **`1.58 x 10^9`**, overflowing IEEE FP16 max (`65,504`) by four orders of magnitude and wiping **55 out of 115** real meeting utterances to empty `NaN` outputs (`68.59%` CER).
- **`w8a8` quantization collapse**: Calibrated `w8a8` INT8 quantization on `rknn-toolkit2` degrades SAN-M attention + FSMN memory blocks to `> 96%` CER, while `w8a16` is unsupported on RK3588 silicon.
- **17.1 MB logits DMA bottleneck**: With vocabulary size `25,055`, returning raw `[1, 170, 25055]` float32 logits copies `17.1 MB` across memory on every utterance.

## Zero-Latency Graph Optimizations (`export_rknn.py`)

1. **Zero-overhead Pre-LN residual stream scaling (`LN(alpha * x) == LN(x)`)**:
   - Upstream SenseVoice ONNX already contains a `Mul(1.0)` node on every SAN-M residual branch (100 nodes across `encoders0.0` + `encoders.0..48`, 40 nodes across `tp_encoders.0..19`).
   - Replacing those unit constants in-place with exact power-of-2 scales **`alpha_1 = 1/256`** (Stack 1) and **`alpha_2 = 1/64`** (Stack 2, plus one entry `Mul` after `after_norm`) drops peak residual magnitudes to `< 160` and LayerNorm `Pow(2)` below `25,000` (`< 65,504`) while adding **zero per-layer operators**.
2. **LayerNorm `eps` floor (`1e-12 -> 1e-4`)**: Prevents FP16 subnormal flushing (`0 / 0 = NaN`) on low-energy frames.
3. **Fused tail `ArgMax(axis=-1)`**: Emits `[1, T_lfr + 4]` token IDs (`~348–680 B`) directly instead of `17.1 MB` logits, saving ~55 ms of DMA/CPU postprocessing per call.
4. **Edge-frame padding + NaN self-healing (`infer_rknn.py`)**: Pads short utterances by repeating the final LFR frame (`pad_edge`) and checks the 4 mandatory rich-transcription prefix tags (`LID`, `SER`, `AED`, `ITN`), automatically retrying once with `pad_zero` if all 4 prefix IDs ever collapse to `0`.

## Real-Silicon Benchmarks (Orange Pi 5 Plus, RK3588)

Evaluated on 115 real far-field meeting utterances from AliMeeting (`657.7 s` total audio; `<= 10 s` subset: `371.7 s`):

| Build / Backend | Hardware Allocation | Mean Latency | NPU RTF | Empty Utterances | CER (115 utts) | CER (`<= 10 s`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Upstream FP32 ONNX (`sherpa-onnx`) | 4x Cortex-A76 CPU | — | — | 0 / 115 | 21.66% | 19.86% |
| RKNN FP16 (naive, unscaled) | RK3588 NPU (Core 0+1+2) | 295.4 ms | 0.092 | 55 / 115 | 68.59% | 66.12% |
| **RKNN FP16 (`5 s` `fp16safe_argmax`)** | **RK3588 NPU (Core 0+1+2)** | **119.7 ms** | **0.037** | **0 / 115** | **21.74%** | **19.91%** |
| **RKNN FP16 (`10 s` `fp16safe_argmax`)** | **RK3588 NPU (Core 0+1+2)** | **239.6 ms** | **0.037** | **0 / 115** | **21.74%** | **19.91%** |

## Package Contents

| File | Size | SHA-256 | Description |
| :--- | ---: | :--- | :--- |
| `sv24_5s_fp16safe_argmax.rknn` | 484,212,331 B | `48c42334713ce0459396c51463415d82f9fbc1c88393be887b7fe21c5a91d7ff` | 5.0 s static bucket (`[1, 83, 560] -> [1, 87]`) |
| `sv24_10s_fp16safe_argmax.rknn` | 488,646,445 B | `13af6f4f706d18b95daa1496c2b986594feb554be74cf41a6ec82bf28e0e5c43` | 10.0 s static bucket (`[1, 166, 560] -> [1, 170]`) |
| `tokens.txt` | 315,894 B | `f449eb28dc567533d7fa59be34e2abca8784f771850c78a47fb731a31429a1dc` | 25,055-entry multilingual BPE + LID/SER/AED tag table |
| `sv24_cmvn.json` | 12,231 B | `99393f559e4bf34f71901d4aec01f45c6f15e56e8d660cf61a28de0d2a4e276d` | 560-dim LFR `neg_mean` and `inv_stddev` |
| `sidecars/*.model.json` | — | — | 5 s (`T_lfr=83`) and 10 s (`T_lfr=166`) bucket metadata sidecars |
| `infer_rknn.py` | — | — | Standalone CLI & Python class with LID/SER/AED tag output |
| `export_rknn.py` | — | — | Pre-LN FP16 graph optimizer + `rknn-toolkit2` compiler |

## Quickstart on RK3588

```bash
pip install numpy soundfile kaldi-native-fbank rknn-toolkit-lite2

python3 infer_rknn.py --model-dir . --wav sample_16k.wav --core core012
```

Example JSON output (returns detected language, emotion, audio event, ITN flag, and transcript):

```json
{
  "wav": "sample_16k.wav",
  "duration_s": 4.12,
  "latency_s": 0.123,
  "rtf": 0.0299,
  "core": "core012",
  "language_tag": "<|zh|>",
  "emotion_tag": "<|NEUTRAL|>",
  "event_tag": "<|Speech|>",
  "itn_tag": "<|withitn|>",
  "text": "我们今天下午三点开一下项目同步会。"
}
```

### Preprocessing Contract

- **Audio**: 16 kHz mono PCM scaled to int16 amplitude (`wav_f32 * 32768.0`).
- **Features**: 80-dim Kaldi **Hamming** Fbank (`window_type="hamming"`, `dither=0.0`, `snip_edges=True`) stacked with `7 x 6` Low Frame Rate (`[T, 80] -> [T_lfr, 560]`), normalized by `(lfr + neg_mean) * inv_stddev` (`sv24_cmvn.json`).
- **Frozen control inputs**: `language = 3` (automatic language detection across `zh`/`en`/`ja`/`ko`/`yue`), `text_norm = 15` (inverse text normalization punctuation enabled).

## Reproducing `.rknn` from Upstream ONNX

```bash
python3 export_rknn.py \
  --src /path/to/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/model.onnx \
  --out-dir ./out \
  --t-lfr 83 166
```

## License & Attribution

- **Model weights & vocabulary** (`*.rknn`, `tokens.txt`, `sv24_cmvn.json`): Governed by the upstream **FunASR Model Open Source License Agreement v1.1** ([MODEL_LICENSE](./MODEL_LICENSE)) from [FunAudioLLM/SenseVoice](https://github.com/FunAudioLLM/SenseVoice).
- **Conversion & inference scripts** (`export_rknn.py`, `infer_rknn.py`, `sidecars/`): Licensed under the [Apache License 2.0](./LICENSE-CODE); see [NOTICE](./NOTICE).

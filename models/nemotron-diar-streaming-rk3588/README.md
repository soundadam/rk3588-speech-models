---
tasks:
- speaker-diarization
domain:
- audio
frameworks:
- other
backbone:
- sortformer
license: other
language:
- en
- zh
tags:
- RK3588
- RKNN
- Speaker-Diarization
- Nemotron
- Sortformer
- Streaming
- Edge-AI
---

# Nemotron-3-Diarization (Streaming Sortformer 8-Speaker) for RK3588 NPU

Zero-PyTorch, zero-NeMo RK3588 FP16 RKNN deployment of the official [NVIDIA Nemotron-3-Diarization](https://huggingface.co/nvidia/Nemotron-3-Diarization) checkpoint (31-layer RoPE Streaming Sortformer with Arrival-Order Speaker Cache, up to `8` speaker slots `S0..S7` at `10 ms` frame resolution).

## Architecture & RK3588 Engineering Design

Deploying a 31-layer Streaming Sortformer `.nemo` model on an embedded ARM board faces two obstacles: heavy `nemo_toolkit` / PyTorch runtime dependencies and severe FP16 LayerNorm overflow in deep RoPE Transformer layers.

1. **Decoupled Pure-NumPy Frontend + AOSC Cache (`frontend.npz` + `infer_rknn.py`)**:
   - Pre-extracts the exact NeMo STFT window (`400`), 128-bin mel filterbank, `8x` frame-stacking `pre_encode` matrix (`1024 -> 512`), and AOSC `learnable_sil_emb` into `frontend.npz` (`2.23 MB`).
   - Runs incremental STFT log-mel, `pre_encode`, and NeMo-equivalent Arrival-Order Speaker Cache (AOSC) compression (`spkcache_len = 264` tokens = `21.12 s` default speaker memory across up to `8` speaker slots `S0..S7`, configurable via `export_rknn.py` / `infer_rknn.py`) in pure NumPy (`< 2 ms` CPU time per step).
2. **Pre-LN Residual Stream Scaling (`alpha = 1/16`, `eps = 1e-4`)**:
   - In unscaled FP32, layer-30 residual magnitudes reach `~605`, causing LayerNorm variance (`Var ~ 3.66 x 10^5`) to exceed IEEE FP16 max (`65,504`) by `5.6x`.
   - Scaling `embed_norm`, every layer's `attn.out_proj`, and `ffn.net.3` by `alpha = 1/16` (`LN(alpha * x) == LN(x)`) keeps whole-network variance `< 1,500` in FP16 with zero extra graph nodes (`max_diff <= 1.4e-5` on ONNX vs. unscaled PyTorch).
3. **Masked Static Token Buckets (`L = 264` and `L = 528`)**:
   - Each `.rknn` bucket accepts `(x: [1, L, 512], valid_mask: [1, L])`, applying `-10000.0` attention key masking and zeroing padded tokens prior to the `k=3` `subpixel_upsample` 1D convolution so padded valid outputs match dynamic-length execution.
   - `L = 264` (`21.12 s`) handles initial chunks in `215 ms`; `L = 528` (`42.24 s` = `264` AOSC cache + `264` chunk, or `264` cache + `100` FIFO + `20` chunk + `30` right-context in `1.6 s` true-streaming mode) handles arbitrarily long closed-set meetings.

## Real-Silicon Benchmarks (Orange Pi 5 Plus, RK3588)

| Artifact / Workload | Shape (`80 ms` tokens -> `10 ms x 8` probs) | Size | RK3588 NPU Latency | Real-Time Factor | Parity vs FP32 PyTorch |
| :--- | :--- | ---: | ---: | ---: | :--- |
| `nemotron_diar_264_fp16.rknn` | `[1, 264, 512] -> [1, 2112, 8]` | 214,854,166 B | **215.0 ms** | **0.010** | **99.970% frame match** (`ONNX max_diff 1.2e-5`) |
| `nemotron_diar_528_fp16.rknn` | `[1, 528, 512] -> [1, 4224, 8]` | 216,922,070 B | — (static 42.24 s bucket) | — | `ONNX max_diff 1.4e-5` |
| 45.3 s multi-speaker meeting (end-to-end) | STFT + AOSC + static bucket routing | — | **2,080.0 ms** (ref. 792-tok upper bound) | **0.046** | Persistent `S0..S7` slots |

- Can also be pinned to a single NPU core (`--core core0`) to run concurrently alongside `ERes2NetV2` (`core1`) and `FireRedASR2-CTC` (`core2`).
- **Practical deployment note**: Open-set far-field diarization remains difficult under heavy overlap and reverberation. In production closed-set meetings, pair Nemotron's turn/overlap segmentation with clean external voiceprint enrollment (`eres2netv2-zh-rk3588`) rather than blind online auto-enrollment.

## Package Contents

| File | Size | SHA-256 | Description |
| :--- | ---: | :--- | :--- |
| `frontend.npz` | 2,234,166 B | `77a2c0cde4a8d6046498dbca3e83d8e75aca100f2b7b61800dff83ddf300f80b` | STFT window, 128-mel filterbank, `pre_encode` & `sil_emb` |
| `nemotron_diar_264_fp16.rknn` | 214,854,166 B | `adb0bef4eeaf1d6fef7ea9fcb8e2b42cfa986be95a9f5837f8d4df376f35a2d2` | 264-token (`21.12 s`) FP16 Sortformer bucket |
| `nemotron_diar_528_fp16.rknn` | 216,922,070 B | `a6a508d69287a60c1ee064b07267268567dc5a2a106163e81812413db40a69c0` | 528-token (`42.24 s`) FP16 Sortformer bucket (`264` cache + `264` chunk) |
| `sidecars/nemotron-diar.model.json` | 911 B | `bb40b24ce33b1e7ac6ef75a6e6fd7ca3fec0d5b1dbddb9d87b0d07887f29cabe` | 264-token bucket sidecar |
| `sidecars/nemotron-diar-528.model.json` | 911 B | `f846b0f6a2cd8bf5c8bdcced31e0ce2675bb6377f5832add8650b86bb79cd54e` | 528-token bucket sidecar |
| `infer_rknn.py` | — | — | Zero-Torch/zero-NeMo offline & streaming CLI + RTTM writer |
| `export_rknn.py` | — | — | Direct `.nemo` -> `frontend.npz` + ONNX + `.rknn` compiler |

## Quickstart on RK3588

```bash
pip install numpy soundfile rknn-toolkit-lite2

# Offline chunked AOSC diarization + RTTM export:
python3 infer_rknn.py --model-dir . --wav meeting_16k.wav --mode offline --out-rttm meeting.rttm

# Low-latency incremental streaming mode (1.6 s chunk + 2.4 s lookahead):
python3 infer_rknn.py --model-dir . --wav meeting_16k.wav --mode streaming --out-rttm meeting_stream.rttm
```

Incremental streaming Python API:

```python
import soundfile as sf
from infer_rknn import StreamingNemotronDiarizer, turns_from_activity

diar = StreamingNemotronDiarizer.from_dir(".", core="core0")
stream = diar.stream(chunk_len=20, rc_len=30, fifo_len=100, update_period=100)

wav, sr = sf.read("meeting_16k.wav", dtype="float32")
probs = []
for i in range(0, len(wav), 8000):  # push 0.5 s frames incrementally
    p = stream.push(wav[i : i + 8000])
    if len(p):
        probs.append(p)
probs.append(stream.finish())
diar.close()
```

## Reproducing from Official `nvidia/Nemotron-3-Diarization.nemo`

`export_rknn.py` unpacks any Sortformer `.nemo` tarball directly without installing `nemo_toolkit`:

```bash
python3 export_rknn.py \
  /path/to/Nemotron-3-Diarization.nemo \
  ./out_official \
  --buckets 264 528
```

## License & Usage Terms

- **Model Weights** (`frontend.npz`, `*.rknn`): Direct FP16 RKNN exports of NVIDIA's official [`nvidia/Nemotron-3-Diarization`](https://huggingface.co/nvidia/Nemotron-3-Diarization) checkpoint (`Nemotron-3-Diarization.nemo`), licensed by NVIDIA Corporation under the **NVIDIA Open Model License** ([NVIDIA-OPEN-MODEL-LICENSE.txt](./NVIDIA-OPEN-MODEL-LICENSE.txt)).
- **Export & Inference Scripts** (`export_rknn.py`, `infer_rknn.py`, `sidecars/`): Licensed under the [Apache License 2.0](./LICENSE-CODE); see [NOTICE](./NOTICE).

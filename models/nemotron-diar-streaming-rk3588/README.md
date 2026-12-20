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
- zh
- en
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

Zero-PyTorch, zero-NeMo RK3588 FP16 RKNN deployment of [NVIDIA Nemotron-3-Diarization](https://huggingface.co/nvidia/Nemotron-3-Diarization) (31-layer RoPE Streaming Sortformer with Arrival-Order Speaker Cache, `8` concurrent speaker slots at `10 ms` frame resolution).

## Architecture & RK3588 Engineering Design

Deploying a 31-layer Streaming Sortformer `.nemo` model on an embedded ARM board faces two obstacles: heavy `nemo_toolkit` / PyTorch runtime dependencies and severe FP16 LayerNorm overflow in deep RoPE Transformer layers.

1. **Decoupled Pure-NumPy Frontend + AOSC Cache (`frontend.npz` + `infer_rknn.py`)**:
   - Pre-extracts the exact NeMo STFT window (`400`), 128-bin mel filterbank, `8x` frame-stacking `pre_encode` matrix (`1024 -> 512`), and AOSC `learnable_sil_emb` into `frontend.npz` (`2.23 MB`).
   - Runs incremental STFT log-mel, `pre_encode`, and NeMo-equivalent Arrival-Order Speaker Cache (AOSC) compression (`528` cache tokens = `42.24 s` speaker memory across up to `8` persistent speaker slots `S0..S7`) in pure NumPy (`< 2 ms` CPU time per step).
2. **Pre-LN Residual Stream Scaling (`alpha = 1/16`, `eps = 1e-4`)**:
   - In unscaled FP32, layer-30 residual magnitudes reach `~605`, causing LayerNorm variance (`Var ~ 3.66 x 10^5`) to exceed IEEE FP16 max (`65,504`) by `5.6x`.
   - Scaling `embed_norm`, every layer's `attn.out_proj`, and `ffn.net.3` by `alpha = 1/16` (`LN(alpha * x) == LN(x)`) keeps whole-network variance `< 1,500` in FP16 with zero extra graph nodes.
3. **Masked Static Token Buckets (`L = 264` and `L = 792`)**:
   - Each `.rknn` bucket accepts `(x: [1, L, 512], valid_mask: [1, L])`, applying `-10000.0` attention key masking and zeroing padded tokens prior to the `k=3` `subpixel_upsample` 1D convolution so padded valid outputs match dynamic-length execution (`99.970%` 10 ms frame match vs FP32 PyTorch).
   - `L = 264` (`21.12 s`) handles initial chunks in `215 ms`; `L = 792` (`63.36 s` = `528` AOSC cache + `264` chunk, or `528` cache + `100` FIFO + `20` chunk + `30` right-context in `1.6 s` true-streaming mode) handles arbitrarily long meetings.

## Real-Silicon Benchmarks (Orange Pi 5 Plus, RK3588)

| Artifact / Workload | Shape (`80 ms` tokens -> `10 ms x 8` probs) | Size |RK3588 NPU Latency (3-core) | Real-Time Factor | Parity vs FP32 PyTorch |
| :--- | :--- | ---: | ---: | ---: | :--- |
| `nemotron_diar_264_fp16.rknn` | `[1, 264, 512] -> [1, 2112, 8]` | 214,854,166 B | **215.0 ms** | **0.010** | **99.970% frame match** |
| `nemotron_diar_792_fp16.rknn` | `[1, 792, 512] -> [1, 6336, 8]` | 221,165,078 B | **938.0 ms** | **0.015** | `max_abs_diff = 0.0049` |
| 45.3 s multi-speaker meeting (end-to-end) | STFT + AOSC + `264`/`792` routing | — | **2,080.0 ms** | **0.046** | Persistent `S0..S7` slots |

- Can also be pinned to a single NPU core (`--core core0`) to run concurrently alongside `ERes2NetV2` (`core1`) and `FireRedASR2-CTC` (`core2`).

## Package Contents

| File | Size | SHA-256 | Description |
| :--- | ---: | :--- | :--- |
| `frontend.npz` | 2,234,166 B | `6a54114faf1da1a61df92dc1b3e3bcfeeaa843874c71636ef82bed4a728d05c7` | STFT window, 128-mel filterbank, `pre_encode` & `sil_emb` |
| `nemotron_diar_264_fp16.rknn` | 214,854,166 B | `378e8aa590cdcdfccc72d71b574059d1cb12f68c99089c0b29cdf77d3578bf62` | 264-token (`21.12 s`) FP16 Sortformer bucket |
| `nemotron_diar_792_fp16.rknn` | 221,165,078 B | `57bb82f55c8de82dbaff42bfeb2c63950b7d1a02680e695272204fe3df58049b` | 792-token (`63.36 s`) FP16 Sortformer bucket |
| `sidecars/nemotron-diar.model.json` | 911 B | `d131fb661ea0f8ca7fed39213ba12483a73c671afd38893d76b450edfb118637` | 264-token bucket sidecar |
| `sidecars/nemotron-diar-792.model.json` | 911 B | `9e9aeaf50f0700dff4c23c5384cd3b8c3336044ba2acbaccde957ba07e75fffb` | 792-token bucket sidecar |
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

## Converting Stock Commercial `nvidia/Nemotron-3-Diarization.nemo`

`export_rknn.py` unpacks any Sortformer `.nemo` tarball directly without installing `nemo_toolkit`:

```bash
python3 export_rknn.py \
  /path/to/Nemotron-3-Diarization.nemo \
  ./out_stock \
  --buckets 264 792
```

## License & Usage Terms

- **Base Model License**: Licensed by NVIDIA Corporation under the NVIDIA Open Model License ([NVIDIA-OPEN-MODEL-LICENSE.txt](./NVIDIA-OPEN-MODEL-LICENSE.txt)).
- **Mandarin Fine-Tuned Weights Notice**: The pre-compiled `.rknn` binaries in this package were exported from a checkpoint fine-tuned on academic Mandarin meeting corpora (including AliMeeting / AISHELL-4, which carry **non-commercial research** dataset terms) and are therefore distributed for **non-commercial academic and research use**. For commercial use, run the one-command `export_rknn.py` workflow above on NVIDIA's stock `Nemotron-3-Diarization.nemo` checkpoint.
- **Export & Inference Scripts** (`export_rknn.py`, `infer_rknn.py`, `sidecars/`): Licensed under the [Apache License 2.0](./LICENSE-CODE); see [NOTICE](./NOTICE).

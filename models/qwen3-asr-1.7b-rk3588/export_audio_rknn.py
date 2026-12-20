"""Export Qwen3-ASR-1.7B Audio Tower to a native 8.0 s (`n_window_infer=800`) FP16 RK3588 RKNN graph.

Combines PyTorch->ONNX wrapper export (pre-fusing `1/sqrt(64)=0.125` into `q_proj * 0.25` and
`k_proj * 0.5`, plus an FP16-safe `-10000.0` key padding mask) with `rknn-toolkit2` compilation.
"""

from __future__ import annotations

import argparse
import copy
import sys
import time
from pathlib import Path

import numpy as np


def chunk_out_len(length: int) -> int:
    """Three stride-2 Conv2d stages map `100` mel frames -> `13` tokens."""
    v = int(length)
    v = (v + 1) // 2
    v = (v + 1) // 2
    v = (v + 1) // 2
    return v


def pack_windows(mel: np.ndarray, feat_len: int, n_chunks: int = 8) -> list[tuple[np.ndarray, np.ndarray, int]]:
    """Pack `(128, L)` log-mel spectrogram into `n_chunks x 100` windows and additive attention masks."""
    win_frames = n_chunks * 100
    seq_len = n_chunks * chunk_out_len(100)
    windows: list[tuple[np.ndarray, np.ndarray, int]] = []
    pos = 0
    while pos < feat_len:
        cur_win_len = min(win_frames, feat_len - pos)
        chunks = np.zeros((n_chunks, 1, 128, 100), dtype=np.float32)
        valid_tokens = 0
        rem = cur_win_len
        c_idx = 0
        while rem > 0:
            cl = min(100, rem)
            chunks[c_idx, 0, :, :cl] = mel[:, pos : pos + cl]
            valid_tokens += chunk_out_len(cl)
            pos += cl
            rem -= cl
            c_idx += 1
        mask = np.full((1, 1, seq_len, seq_len), -10000.0, dtype=np.float32)
        mask[:, :, :, :valid_tokens] = 0.0
        windows.append((chunks, mask, valid_tokens))
    return windows


def export_audio_onnx(
    model_path: Path,
    out_onnx: Path,
    *,
    n_chunks: int = 8,
    qwen_asr_src: Path | None = None,
    verify_wavs: list[Path] | None = None,
) -> Path:
    import onnxruntime as ort
    import torch
    import torch.nn.functional as F
    from torch import nn

    if qwen_asr_src is not None:
        core_dir = qwen_asr_src / "qwen_asr" / "core"
        sys.path.insert(0, str(core_dir if core_dir.is_dir() else qwen_asr_src))

    try:
        from qwen_asr.core.transformers_backend.modeling_qwen3_asr import (
            Qwen3ASRForConditionalGeneration,
        )
    except ImportError:
        from transformers_backend.modeling_qwen3_asr import Qwen3ASRForConditionalGeneration

    class NativeWindowAudioEncoder(nn.Module):
        """Mathematically equivalent static-window wrapper for `Qwen3ASRAudioEncoder`."""

        def __init__(self, tower: nn.Module, chunks: int = 8) -> None:
            super().__init__()
            self.n_chunks = chunks
            self.tokens_per_chunk = chunk_out_len(100)
            self.seq_len = chunks * self.tokens_per_chunk
            self.num_heads = tower.config.encoder_attention_heads
            self.d_model = tower.config.d_model
            self.head_dim = self.d_model // self.num_heads

            self.conv2d1 = copy.deepcopy(tower.conv2d1)
            self.conv2d2 = copy.deepcopy(tower.conv2d2)
            self.conv2d3 = copy.deepcopy(tower.conv2d3)
            self.conv_out = copy.deepcopy(tower.conv_out)
            self.register_buffer(
                "pos_emb",
                tower.positional_embedding.positional_embedding[: self.tokens_per_chunk, :].detach().clone().float(),
            )
            self.layers = copy.deepcopy(tower.layers)
            q_scale = 0.25
            k_scale = (self.head_dim**-0.5) / q_scale
            with torch.no_grad():
                for layer in self.layers:
                    sa = layer.self_attn
                    sa.q_proj.weight.mul_(q_scale)
                    if sa.q_proj.bias is not None:
                        sa.q_proj.bias.mul_(q_scale)
                    sa.k_proj.weight.mul_(k_scale)
                    if sa.k_proj.bias is not None:
                        sa.k_proj.bias.mul_(k_scale)

            self.ln_post = copy.deepcopy(tower.ln_post)
            self.proj1 = copy.deepcopy(tower.proj1)
            self.proj2 = copy.deepcopy(tower.proj2)

        def forward(self, mel_chunks: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
            x = F.gelu(self.conv2d1(mel_chunks))
            x = F.gelu(self.conv2d2(x))
            x = F.gelu(self.conv2d3(x))
            b, c, f, t = x.shape
            x = x.permute(0, 3, 1, 2).reshape(b, t, c * f)
            x = self.conv_out(x) + self.pos_emb.unsqueeze(0)
            x = x.reshape(1, self.seq_len, self.d_model)

            s_len, h_num, h_dim = self.seq_len, self.num_heads, self.head_dim
            for layer in self.layers:
                residual = x
                h = layer.self_attn_layer_norm(x)
                sa = layer.self_attn
                q = sa.q_proj(h).reshape(1, s_len, h_num, h_dim).transpose(1, 2)
                k = sa.k_proj(h).reshape(1, s_len, h_num, h_dim).permute(0, 2, 3, 1)
                v = sa.v_proj(h).reshape(1, s_len, h_num, h_dim).transpose(1, 2)
                attn = torch.softmax(torch.matmul(q, k) + attn_mask, dim=-1)
                out = torch.matmul(attn, v).transpose(1, 2).reshape(1, s_len, self.d_model)
                x = residual + sa.out_proj(out)

                residual = x
                h = layer.final_layer_norm(x)
                x = residual + layer.fc2(F.gelu(layer.fc1(h)))

            x = self.ln_post(x)
            return self.proj2(F.gelu(self.proj1(x)))

    t0 = time.perf_counter()
    model = Qwen3ASRForConditionalGeneration.from_pretrained(str(model_path), dtype=torch.float32)
    tower = model.thinker.audio_tower.eval()
    tower.config._attn_implementation = "eager"
    for layer in tower.layers:
        layer.self_attn.config._attn_implementation = "eager"

    wrapper = NativeWindowAudioEncoder(tower, chunks=n_chunks).eval()
    print(
        f"Built NativeWindowAudioEncoder (n_chunks={n_chunks}, seq_len={wrapper.seq_len}) "
        f"in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )

    if verify_wavs:
        import soundfile as sf
        from transformers import WhisperFeatureExtractor

        fe = WhisperFeatureExtractor.from_pretrained(str(model_path))
        for wav_path in verify_wavs:
            wav, sr = sf.read(str(wav_path), dtype="float32")
            if wav.ndim == 2:
                wav = wav.mean(axis=-1)
            out_fe = fe(wav, sampling_rate=sr, return_attention_mask=True, return_tensors="np")
            mel = out_fe["input_features"][0].astype(np.float32)
            flen = int(out_fe["attention_mask"][0].sum())
            with torch.no_grad():
                ref = tower(
                    torch.from_numpy(mel[:, :flen]),
                    feature_lens=torch.tensor([flen], dtype=torch.long),
                ).last_hidden_state.numpy()
                parts = [
                    wrapper(torch.from_numpy(ch), torch.from_numpy(mk))[0, :vt].numpy()
                    for ch, mk, vt in pack_windows(mel, flen, n_chunks)
                ]
                got = np.concatenate(parts, axis=0)
            diff = np.abs(ref - got)
            cos = float(np.dot(ref.ravel(), got.ravel()) / (np.linalg.norm(ref) * np.linalg.norm(got) + 1e-12))
            print(
                f"  Parity {wav_path.name} (frames={flen}, tokens={ref.shape[0]}): "
                f"max_abs_diff={diff.max():.2e} cos={cos:.7f}",
                flush=True,
            )

    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    dummy_mel = torch.zeros((n_chunks, 1, 128, 100), dtype=torch.float32)
    dummy_mask = torch.zeros((1, 1, wrapper.seq_len, wrapper.seq_len), dtype=torch.float32)
    torch.onnx.export(
        wrapper,
        (dummy_mel, dummy_mask),
        str(out_onnx),
        input_names=["mel_chunks", "attn_mask"],
        output_names=["audio_features"],
        opset_version=17,
        dynamo=False,
    )

    rng = np.random.default_rng(0)
    rand_mel = rng.standard_normal((n_chunks, 1, 128, 100)).astype(np.float32)
    sess = ort.InferenceSession(str(out_onnx), providers=["CPUExecutionProvider"])
    y_ort = sess.run(None, {"mel_chunks": rand_mel, "attn_mask": dummy_mask.numpy()})[0]
    with torch.no_grad():
        y_pt = wrapper(torch.from_numpy(rand_mel), dummy_mask).numpy()
    print(
        f"  ONNX vs PyTorch max_abs_diff={np.abs(y_ort - y_pt).max():.2e} "
        f"({out_onnx.stat().st_size / 1e6:.1f} MB)",
        flush=True,
    )
    return out_onnx


def compile_audio_rknn(
    onnx_path: Path,
    rknn_path: Path,
    *,
    n_chunks: int = 8,
    target: str = "rk3588",
    opt_level: int = 3,
    compress_weight: bool = True,
) -> Path:
    from rknn.api import RKNN

    t0 = time.perf_counter()
    seq_len = n_chunks * chunk_out_len(100)
    rknn = RKNN(verbose=False)
    try:
        if (
            rknn.config(
                target_platform=target,
                optimization_level=opt_level,
                float_dtype="float16",
                compress_weight=compress_weight,
                enable_flash_attention=False,
            )
            != 0
        ):
            raise RuntimeError("rknn.config failed")
        if (
            rknn.load_onnx(
                model=str(onnx_path),
                inputs=["mel_chunks", "attn_mask"],
                input_size_list=[[n_chunks, 1, 128, 100], [1, 1, seq_len, seq_len]],
            )
            != 0
        ):
            raise RuntimeError("rknn.load_onnx failed")
        if rknn.build(do_quantization=False) != 0:
            raise RuntimeError("rknn.build failed")
        rknn_path.parent.mkdir(parents=True, exist_ok=True)
        if rknn.export_rknn(str(rknn_path)) != 0:
            raise RuntimeError("rknn.export_rknn failed")
    finally:
        rknn.release()

    mb = rknn_path.stat().st_size / (1024 * 1024)
    print(f"Exported {rknn_path}: {mb:.1f} MB in {time.perf_counter() - t0:.1f}s", flush=True)
    return rknn_path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-path", type=Path, help="Path to local Qwen/Qwen3-ASR-1.7B directory.")
    ap.add_argument("--qwen-asr-src", type=Path, default=None, help="Optional path to Qwen3-ASR source repo.")
    ap.add_argument("--onnx", type=Path, default=Path("out/qwen3_audio_8s.onnx"), help="Intermediate ONNX path.")
    ap.add_argument("--out-rknn", type=Path, default=Path("out/qwen3_audio_8s_fp16.rknn"), help="Output .rknn path.")
    ap.add_argument("--n-chunks", type=int, default=8, help="100-frame mel chunks per static window (8 = 8.0 s).")
    ap.add_argument("--target", default="rk3588")
    ap.add_argument("--verify-wavs", type=Path, nargs="*", default=None)
    ap.add_argument("--onnx-only", action="store_true", help="Stop after exporting & verifying ONNX.")
    ap.add_argument("--compile-only", action="store_true", help="Compile an existing --onnx without loading PyTorch.")
    args = ap.parse_args()

    if not args.compile_only:
        if args.model_path is None:
            ap.error("--model-path is required unless --compile-only is set")
        export_audio_onnx(
            args.model_path,
            args.onnx,
            n_chunks=args.n_chunks,
            qwen_asr_src=args.qwen_asr_src,
            verify_wavs=args.verify_wavs,
        )
    if not args.onnx_only:
        compile_audio_rknn(args.onnx, args.out_rknn, n_chunks=args.n_chunks, target=args.target)


if __name__ == "__main__":
    main()

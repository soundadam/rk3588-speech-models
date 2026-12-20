"""Standalone RK3588 NPU speaker embedding & verification CLI for 3D-Speaker ERes2NetV2.

Runtime dependencies on RK3588 board:
    pip install numpy soundfile kaldi-native-fbank rknn-toolkit-lite2
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

SAMPLE_RATE = 16000
WIN = 400
HOP = 160
MEL_BINS = 80
MIN_EMBED_FRAMES = 25

DEFAULT_BUCKETS = (
    (300, "eres2netv2_3s_fp16.rknn"),
    (500, "eres2netv2_5s_fp16.rknn"),
)


def unit_norm(v: np.ndarray, eps: float = 1e-12) -> np.ndarray | None:
    """Return L2-normalized float32 vector, or None if vector norm is near zero."""
    arr = np.asarray(v, dtype=np.float32).reshape(-1)
    nrm = float(np.linalg.norm(arr))
    if not np.isfinite(nrm) or nrm <= eps:
        return None
    return (arr / nrm).astype(np.float32)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    ua, ub = unit_norm(a), unit_norm(b)
    if ua is None or ub is None:
        return 0.0
    return float(np.dot(ua, ub))


def resample_linear_16k(pcm: np.ndarray, sr: int) -> np.ndarray:
    x = np.ascontiguousarray(pcm, dtype=np.float32).reshape(-1)
    if sr == SAMPLE_RATE or len(x) == 0:
        return x
    out_len = max(1, round(len(x) * SAMPLE_RATE / sr))
    xp = np.linspace(0.0, 1.0, num=len(x), endpoint=False)
    xq = np.linspace(0.0, 1.0, num=out_len, endpoint=False)
    return np.interp(xq, xp, x).astype(np.float32)


def compute_fbank_normalized(pcm_f32: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Extract 80-dim Kaldi Povey Fbank on normalized `[-1, 1]` waveform (`scale=1.0`)."""
    import kaldi_native_fbank as knf

    opts = knf.FbankOptions()
    opts.frame_opts.dither = 0.0
    opts.frame_opts.snip_edges = True
    opts.frame_opts.samp_freq = float(sr)
    opts.frame_opts.window_type = "povey"
    opts.mel_opts.num_bins = MEL_BINS
    fb = knf.OnlineFbank(opts)
    wav = np.asarray(pcm_f32, dtype=np.float32).reshape(-1)
    fb.accept_waveform(float(sr), wav.tolist())
    fb.input_finished()
    n = fb.num_frames_ready
    out = np.empty((n, MEL_BINS), dtype=np.float32)
    for i in range(n):
        out[i] = fb.get_frame(i)
    return out


def pad_zero(feats: np.ndarray, target_frames: int) -> np.ndarray:
    """Zero-pad `[n, 80]` mean-centered features to `[1, target_frames, 80]`."""
    x = np.zeros((1, target_frames, feats.shape[1]), dtype=np.float32)
    n = min(len(feats), target_frames)
    x[0, :n] = feats[:n]
    return x


@dataclass(frozen=True)
class BucketRuntime:
    frames: int
    runner: Any  # Callable[[np.ndarray], np.ndarray]


def _core_mask_value(rknn_cls: Any, core: str) -> int:
    mapping = {
        "auto": rknn_cls.NPU_CORE_AUTO,
        "core0": rknn_cls.NPU_CORE_0,
        "core1": rknn_cls.NPU_CORE_1,
        "core2": rknn_cls.NPU_CORE_2,
        "core01": rknn_cls.NPU_CORE_0_1,
        "core012": rknn_cls.NPU_CORE_0_1_2,
    }
    if core not in mapping:
        raise ValueError(f"unsupported core mask {core!r}")
    return mapping[core]


def discover_buckets(model_dir: Path) -> list[tuple[int, Path]]:
    found: list[tuple[int, Path]] = []
    for side_dir in (model_dir, model_dir / "sidecars"):
        if not side_dir.is_dir():
            continue
        for side_path in sorted(side_dir.glob("*.model.json")):
            doc = json.loads(side_path.read_text(encoding="utf-8"))
            rknn_name = (doc.get("files") or {}).get("rknn")
            frames = doc.get("frames")
            if rknn_name and frames:
                candidate = model_dir / rknn_name
                if candidate.is_file():
                    found.append((int(frames), candidate))
        if found:
            break
    if not found:
        for frames, fname in DEFAULT_BUCKETS:
            candidate = model_dir / fname
            if candidate.is_file():
                found.append((frames, candidate))
    if not found:
        raise FileNotFoundError(
            f"no ERes2NetV2 .rknn files found in {model_dir} "
            f"(expected {[name for _, name in DEFAULT_BUCKETS]})"
        )
    dedup = {frames: path for frames, path in found}
    return sorted(dedup.items(), key=lambda item: item[0])


class ERes2NetV2RknnEmbedder:
    """Static-bucket 192-d speaker embedder for RK3588 (`3s` / `5s` buckets)."""

    def __init__(self, buckets: list[BucketRuntime], *, feature_fn=compute_fbank_normalized, close_fn=None) -> None:
        if not buckets:
            raise ValueError("at least one RKNN bucket is required")
        self.buckets = sorted(buckets, key=lambda b: b.frames)
        self._feature_fn = feature_fn
        self._close_fn = close_fn

    @classmethod
    def from_dir(cls, model_dir: str | Path, *, core: str = "core1") -> ERes2NetV2RknnEmbedder:
        os.environ.setdefault("RKNN_LOG_LEVEL", "1")
        from rknnlite.api import RKNNLite

        root = Path(model_dir)
        mask = _core_mask_value(RKNNLite, core)
        runtimes: list[RKNNLite] = []
        buckets: list[BucketRuntime] = []
        for frames, rknn_path in discover_buckets(root):
            rt = RKNNLite(verbose=False)
            if rt.load_rknn(str(rknn_path)) != 0:
                raise RuntimeError(f"load_rknn failed: {rknn_path}")
            if rt.init_runtime(core_mask=mask) != 0:
                raise RuntimeError(f"init_runtime failed: {rknn_path}")
            runtimes.append(rt)
            buckets.append(BucketRuntime(frames=frames, runner=lambda x, _rt=rt: _rt.inference(inputs=[x])[0]))

        def _close() -> None:
            for rt in runtimes:
                rt.release()

        return cls(buckets, close_fn=_close)

    def select_bucket(self, num_frames: int) -> BucketRuntime:
        for b in self.buckets:
            if num_frames <= b.frames:
                return b
        return self.buckets[-1]

    def _run_bucket(self, bucket: BucketRuntime, feats: np.ndarray) -> np.ndarray:
        out = bucket.runner(pad_zero(feats, bucket.frames))
        return np.asarray(out, dtype=np.float32).reshape(-1)

    def embed(self, pcm: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
        """Extract 192-d L2-normalized speaker embedding from mono waveform."""
        pcm_16k = resample_linear_16k(pcm, sr)
        if len(pcm_16k) < WIN:
            raise ValueError(f"audio too short ({len(pcm_16k) / SAMPLE_RATE:.2f}s < 0.25s)")
        feats = self._feature_fn(pcm_16k, SAMPLE_RATE)
        if len(feats) < MIN_EMBED_FRAMES:
            raise ValueError(f"fbank frames ({len(feats)}) below minimum {MIN_EMBED_FRAMES}")
        feats = feats - feats.mean(axis=0, keepdims=True)

        largest = self.buckets[-1]
        if len(feats) <= largest.frames:
            vec = unit_norm(self._run_bucket(self.select_bucket(len(feats)), feats))
        else:
            hop = max(1, largest.frames // 2)
            starts = list(range(0, len(feats) - largest.frames + 1, hop))
            if starts[-1] != len(feats) - largest.frames:
                starts.append(len(feats) - largest.frames)
            win_vecs = [unit_norm(self._run_bucket(largest, feats[i : i + largest.frames])) for i in starts]
            valid_vecs = [v for v in win_vecs if v is not None]
            vec = unit_norm(np.mean(valid_vecs, axis=0)) if valid_vecs else None

        if vec is None:
            raise ValueError("speaker embedding collapsed to zero norm")
        return vec

    def close(self) -> None:
        if callable(self._close_fn):
            self._close_fn()


def main() -> None:
    ap = argparse.ArgumentParser(description="Extract 192-d speaker embeddings and pairwise cosine similarity.")
    ap.add_argument("--model-dir", type=Path, default=Path(__file__).resolve().parent)
    ap.add_argument("--wav", type=Path, nargs="+", required=True, help="One or more input WAV/FLAC files.")
    ap.add_argument("--core", default="core1", choices=["auto", "core0", "core1", "core2", "core01", "core012"])
    ap.add_argument("--out-npy", type=Path, default=None, help="Optional path to save `[N, 192]` embeddings.")
    args = ap.parse_args()

    import soundfile as sf

    embedder = ERes2NetV2RknnEmbedder.from_dir(args.model_dir, core=args.core)
    embeddings: list[np.ndarray] = []
    records: list[dict[str, Any]] = []
    try:
        for wav_path in args.wav:
            wav, sr = sf.read(str(wav_path), dtype="float32")
            if wav.ndim == 2:
                wav = wav.mean(axis=-1)
            dur = len(wav) / float(sr)
            t0 = time.perf_counter()
            emb = embedder.embed(wav, sr)
            dt = time.perf_counter() - t0
            embeddings.append(emb)
            records.append(
                {
                    "wav": str(wav_path),
                    "duration_s": round(dur, 3),
                    "latency_ms": round(dt * 1000.0, 2),
                    "norm": round(float(np.linalg.norm(emb)), 6),
                    "preview_4": [round(float(v), 5) for v in emb[:4]],
                }
            )
    finally:
        embedder.close()

    if args.out_npy is not None:
        np.save(args.out_npy, np.stack(embeddings, axis=0))

    pairs: list[dict[str, Any]] = []
    for i in range(len(embeddings)):
        for j in range(i + 1, len(embeddings)):
            pairs.append(
                {
                    "a": str(args.wav[i]),
                    "b": str(args.wav[j]),
                    "cosine_similarity": round(cosine_similarity(embeddings[i], embeddings[j]), 6),
                }
            )

    print(json.dumps({"records": records, "pairwise_cosine": pairs}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

"""Standalone RK3588 NPU inference for FireRedASR2-CTC (v3 allfuse, 5s / 10s buckets).

Runtime dependencies on RK3588 board:
    pip install numpy soundfile kaldi-native-fbank rknn-toolkit-lite2
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

SAMPLE_RATE = 16000
WIN = 400
HOP = 160
MEL_BINS = 80
BLANK_ID = 0
_SPECIAL_TOKEN_RE = re.compile(r"<[a-z_]+>")

DEFAULT_BUCKETS = (
    (500, "firered_v3_5s_allfuse.rknn"),
    (1000, "firered_v3_10s_allfuse.rknn"),
)


def frames_for(num_samples: int) -> int:
    """Return exact snip_edges frame count for 16 kHz PCM samples."""
    return 0 if num_samples < WIN else 1 + (num_samples - WIN) // HOP


def samples_for(num_frames: int) -> int:
    """Return exact PCM sample count producing `num_frames` snip_edges frames."""
    return WIN + (num_frames - 1) * HOP


def resample_linear_16k(pcm: np.ndarray, sr: int) -> np.ndarray:
    """Resample mono float32 waveform to 16 kHz when input rate differs."""
    x = np.ascontiguousarray(pcm, dtype=np.float32).reshape(-1)
    if sr == SAMPLE_RATE or len(x) == 0:
        return x
    out_len = max(1, round(len(x) * SAMPLE_RATE / sr))
    xp = np.linspace(0.0, 1.0, num=len(x), endpoint=False)
    xq = np.linspace(0.0, 1.0, num=out_len, endpoint=False)
    return np.interp(xq, xp, x).astype(np.float32)


def compute_fbank(pcm_f32: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Extract 80-dim Kaldi Povey Fbank scaled to int16 amplitude (`* 32768.0`)."""
    import kaldi_native_fbank as knf

    opts = knf.FbankOptions()
    opts.frame_opts.dither = 0.0
    opts.frame_opts.snip_edges = True
    opts.frame_opts.samp_freq = float(sr)
    opts.frame_opts.window_type = "povey"
    opts.mel_opts.num_bins = MEL_BINS
    fb = knf.OnlineFbank(opts)
    wav = np.asarray(pcm_f32, dtype=np.float32).reshape(-1) * 32768.0
    fb.accept_waveform(float(sr), wav.tolist())
    fb.input_finished()
    n = fb.num_frames_ready
    out = np.empty((n, MEL_BINS), dtype=np.float32)
    for i in range(n):
        out[i] = fb.get_frame(i)
    return out


def pad_edge(feats: np.ndarray, target_frames: int) -> np.ndarray:
    """Pad `[n, 80]` features to `[1, target_frames, 80]` by repeating the last valid frame.

    Repeating the edge frame avoids zero-variance `0/0` NaNs inside FP16 LayerNorm.
    """
    n = min(len(feats), target_frames)
    if n <= 0:
        raise ValueError("features must contain at least one frame")
    x = np.empty((1, target_frames, feats.shape[1]), dtype=np.float32)
    x[0, :] = feats[n - 1]
    x[0, :n] = feats[:n]
    return x


def load_tokens(path: str | Path) -> list[str]:
    """Load sherpa-style `tokens.txt` (`<token> <id>` per line) into an ID-indexed list."""
    table: dict[int, str] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            tok, idx = line.rsplit(" ", 1)
            table[int(idx)] = tok
    return [table.get(i, "") for i in range(max(table) + 1)] if table else []


def ctc_greedy(ids: np.ndarray, tokens: list[str], blank: int = BLANK_ID) -> str:
    """Collapse repeated IDs, remove blank (0) and `<...>` control tokens."""
    out: list[str] = []
    prev = -1
    for t in np.asarray(ids, dtype=np.int64).reshape(-1).tolist():
        if t != blank and t != prev and 0 <= t < len(tokens) and not _SPECIAL_TOKEN_RE.fullmatch(tokens[t]):
            out.append(tokens[t])
        prev = t
    return " ".join("".join(out).replace("\u2581", " ").split())


@dataclass(frozen=True)
class BucketRuntime:
    frames: int
    runner: Any  # Callable[[np.ndarray], np.ndarray]

    @property
    def max_samples(self) -> int:
        return samples_for(self.frames)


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
        raise ValueError(f"unsupported core mask {core!r}; choose from {sorted(mapping)}")
    return mapping[core]


def discover_buckets(model_dir: Path) -> list[tuple[int, Path]]:
    """Discover `(frames, rknn_path)` pairs from sidecars or default filenames."""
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
            f"no FireRed .rknn bucket files found in {model_dir} "
            f"(expected {[name for _, name in DEFAULT_BUCKETS]})"
        )
    dedup = {frames: path for frames, path in found}
    return sorted(dedup.items(), key=lambda item: item[0])


class FireRedRknnASR:
    """Static-bucket FireRedASR2-CTC recognizer for RK3588."""

    def __init__(
        self,
        buckets: list[BucketRuntime],
        tokens: list[str],
        mean: np.ndarray,
        inv_std: np.ndarray,
        *,
        feature_fn=compute_fbank,
        close_fn=None,
    ) -> None:
        if not buckets:
            raise ValueError("at least one RKNN bucket is required")
        self.buckets = sorted(buckets, key=lambda b: b.frames)
        self.tokens = tokens
        self.mean = np.asarray(mean, dtype=np.float32)
        self.inv_std = np.asarray(inv_std, dtype=np.float32)
        self._feature_fn = feature_fn
        self._close_fn = close_fn

    @classmethod
    def from_dir(cls, model_dir: str | Path, *, core: str = "core2") -> FireRedRknnASR:
        os.environ.setdefault("RKNN_LOG_LEVEL", "1")
        from rknnlite.api import RKNNLite

        root = Path(model_dir)
        tokens = load_tokens(root / "tokens.txt")
        cmvn = json.loads((root / "cmvn.json").read_text(encoding="utf-8"))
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

        return cls(buckets, tokens, cmvn["mean"], cmvn["inv_stddev"], close_fn=_close)

    def split_ranges(self, num_samples: int) -> list[tuple[int, int]]:
        cap = self.buckets[-1].max_samples
        k = max(1, math.ceil(num_samples / cap))
        step = math.ceil(num_samples / k)
        return [(a, min(num_samples, a + step)) for a in range(0, num_samples, step)] or [(0, 0)]

    def select_bucket(self, num_frames: int) -> BucketRuntime:
        for b in self.buckets:
            if num_frames <= b.frames:
                return b
        return self.buckets[-1]

    def _decode_chunk(self, pcm_16k: np.ndarray) -> str:
        if len(pcm_16k) < WIN:
            return ""
        feats = (self._feature_fn(pcm_16k, SAMPLE_RATE) - self.mean) * self.inv_std
        if len(feats) == 0:
            return ""
        bucket = self.select_bucket(len(feats))
        out = np.asarray(bucket.runner(pad_edge(feats, bucket.frames)))
        valid_out = max(1, (min(len(feats), bucket.frames) - 1) // 4)
        ids = out[0].argmax(axis=-1) if out.ndim == 3 else out.reshape(-1)
        return ctc_greedy(ids[:valid_out], self.tokens)

    def transcribe(self, pcm: np.ndarray, sr: int = SAMPLE_RATE) -> str:
        pcm_16k = resample_linear_16k(pcm, sr)
        parts = [self._decode_chunk(pcm_16k[a:b]) for a, b in self.split_ranges(len(pcm_16k))]
        return " ".join(p for p in parts if p)

    def close(self) -> None:
        if callable(self._close_fn):
            self._close_fn()


def main() -> None:
    ap = argparse.ArgumentParser(description="Run FireRedASR2-CTC RKNN inference on RK3588.")
    ap.add_argument("--model-dir", type=Path, default=Path(__file__).resolve().parent)
    ap.add_argument("--wav", type=Path, required=True, help="Input audio file (WAV/FLAC).")
    ap.add_argument("--core", default="core2", choices=["auto", "core0", "core1", "core2", "core01", "core012"])
    args = ap.parse_args()

    import soundfile as sf

    wav, sr = sf.read(str(args.wav), dtype="float32")
    if wav.ndim == 2:
        wav = wav.mean(axis=-1)
    dur = len(wav) / float(sr)

    asr = FireRedRknnASR.from_dir(args.model_dir, core=args.core)
    try:
        t0 = time.perf_counter()
        text = asr.transcribe(wav, sr)
        dt = time.perf_counter() - t0
    finally:
        asr.close()

    print(
        json.dumps(
            {
                "wav": str(args.wav),
                "duration_s": round(dur, 3),
                "latency_s": round(dt, 3),
                "rtf": round(dt / max(dur, 1e-3), 4),
                "core": args.core,
                "text": text,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()

"""Standalone RK3588 NPU inference CLI for SenseVoice-2024 (multilingual ASR + LID + SER + AED).

Runtime dependencies on RK3588 board:
    pip install numpy soundfile kaldi-native-fbank rknn-toolkit-lite2
"""

from __future__ import annotations

import argparse
import json
import math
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
LFR_M = 7
LFR_N = 6
BLANK_ID = 0

DEFAULT_BUCKETS = (
    (83, "sv24_5s_fp16safe_argmax.rknn"),
    (166, "sv24_10s_fp16safe_argmax.rknn"),
)


def max_samples_for_lfr(lfr_frames: int) -> int:
    """Maximum 16 kHz sample count fitting within `lfr_frames` (`7x6` LFR)."""
    fbank_frames = lfr_frames * LFR_N
    return WIN + (fbank_frames - 1) * HOP


def resample_linear_16k(pcm: np.ndarray, sr: int) -> np.ndarray:
    x = np.ascontiguousarray(pcm, dtype=np.float32).reshape(-1)
    if sr == SAMPLE_RATE or len(x) == 0:
        return x
    out_len = max(1, round(len(x) * SAMPLE_RATE / sr))
    xp = np.linspace(0.0, 1.0, num=len(x), endpoint=False)
    xq = np.linspace(0.0, 1.0, num=out_len, endpoint=False)
    return np.interp(xq, xp, x).astype(np.float32)


def compute_fbank_hamming(pcm_f32: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Extract 80-dim Kaldi Hamming Fbank scaled to int16 amplitude (`* 32768.0`)."""
    import kaldi_native_fbank as knf

    opts = knf.FbankOptions()
    opts.frame_opts.dither = 0.0
    opts.frame_opts.snip_edges = True
    opts.frame_opts.samp_freq = float(sr)
    opts.frame_opts.window_type = "hamming"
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


def apply_lfr(feats: np.ndarray, m: int = LFR_M, n: int = LFR_N) -> np.ndarray:
    """Apply SenseVoice `7x6` Low Frame Rate stacking (`[T, 80] -> [T_lfr, 560]`)."""
    t_len = feats.shape[0]
    if t_len == 0:
        return np.zeros((1, MEL_BINS * m), dtype=np.float32)
    left_pad = np.repeat(feats[:1], (m - 1) // 2, axis=0)
    padded = np.concatenate([left_pad, feats], axis=0)
    total = padded.shape[0]
    t_lfr = int(np.ceil((total - (m - 1) // 2) / n))
    rows: list[np.ndarray] = []
    for i in range(t_lfr):
        s = i * n
        chunk = padded[s : s + m]
        if chunk.shape[0] < m:
            tail_pad = np.repeat(padded[-1:], m - chunk.shape[0], axis=0)
            chunk = np.concatenate([chunk, tail_pad], axis=0)
        rows.append(chunk.reshape(-1))
    return np.stack(rows, axis=0).astype(np.float32)


def pad_edge(lfr: np.ndarray, target_frames: int) -> np.ndarray:
    n = min(len(lfr), target_frames)
    x = np.empty((1, target_frames, lfr.shape[1]), dtype=np.float32)
    x[0, :] = lfr[n - 1]
    x[0, :n] = lfr[:n]
    return x


def pad_zero(lfr: np.ndarray, target_frames: int) -> np.ndarray:
    n = min(len(lfr), target_frames)
    x = np.zeros((1, target_frames, lfr.shape[1]), dtype=np.float32)
    x[0, :n] = lfr[:n]
    return x


def load_tokens(path: str | Path) -> list[str]:
    table: dict[int, str] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            tok, idx = line.rsplit(" ", 1)
            table[int(idx)] = tok
    return [table.get(i, "") for i in range(max(table) + 1)] if table else []


def decode_sensevoice_ids(ids: np.ndarray, tokens: list[str], *, blank_id: int = BLANK_ID) -> dict[str, Any]:
    """Decode 4 rich-transcription prefix tags (`LID`, `SER`, `AED`, `ITN`) and CTC transcript."""
    flat = np.asarray(ids, dtype=np.int64).reshape(-1)
    prefix_ids = flat[:4].tolist()
    tags = [tokens[t] if 0 <= t < len(tokens) else "" for t in prefix_ids]

    pieces: list[str] = []
    prev = -1
    for tid in flat[4:].tolist():
        if tid != blank_id and tid != prev and 0 <= tid < len(tokens):
            tok = tokens[tid]
            if not (tok.startswith("<|") and tok.endswith("|>")):
                pieces.append(tok)
        prev = tid
    text = "".join(pieces).replace("\u2581", " ").strip()
    return {
        "language_tag": tags[0] if len(tags) > 0 else "",
        "emotion_tag": tags[1] if len(tags) > 1 else "",
        "event_tag": tags[2] if len(tags) > 2 else "",
        "itn_tag": tags[3] if len(tags) > 3 else "",
        "text": text,
    }


@dataclass(frozen=True)
class BucketRuntime:
    lfr_frames: int
    runner: Any  # Callable[[np.ndarray], np.ndarray]

    @property
    def max_samples(self) -> int:
        return max_samples_for_lfr(self.lfr_frames)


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
            f"no SenseVoice .rknn files found in {model_dir} "
            f"(expected {[name for _, name in DEFAULT_BUCKETS]})"
        )
    dedup = {frames: path for frames, path in found}
    return sorted(dedup.items(), key=lambda item: item[0])


class SenseVoiceRknnASR:
    """Static-bucket SenseVoice-2024 recognizer (`5s` / `10s`) with NaN self-healing."""

    def __init__(
        self,
        buckets: list[BucketRuntime],
        tokens: list[str],
        neg_mean: np.ndarray,
        inv_std: np.ndarray,
        *,
        feature_fn=compute_fbank_hamming,
        close_fn=None,
    ) -> None:
        if not buckets:
            raise ValueError("at least one RKNN bucket is required")
        self.buckets = sorted(buckets, key=lambda b: b.lfr_frames)
        self.tokens = tokens
        self.neg_mean = np.asarray(neg_mean, dtype=np.float32)
        self.inv_std = np.asarray(inv_std, dtype=np.float32)
        self._feature_fn = feature_fn
        self._close_fn = close_fn

    @classmethod
    def from_dir(cls, model_dir: str | Path, *, core: str = "core012") -> SenseVoiceRknnASR:
        os.environ.setdefault("RKNN_LOG_LEVEL", "1")
        from rknnlite.api import RKNNLite

        root = Path(model_dir)
        tokens = load_tokens(root / "tokens.txt")
        cmvn_path = root / "sv24_cmvn.json" if (root / "sv24_cmvn.json").is_file() else root / "cmvn.json"
        cmvn = json.loads(cmvn_path.read_text(encoding="utf-8"))
        mask = _core_mask_value(RKNNLite, core)

        runtimes: list[RKNNLite] = []
        buckets: list[BucketRuntime] = []
        for lfr_frames, rknn_path in discover_buckets(root):
            rt = RKNNLite(verbose=False)
            if rt.load_rknn(str(rknn_path)) != 0:
                raise RuntimeError(f"load_rknn failed: {rknn_path}")
            if rt.init_runtime(core_mask=mask) != 0:
                raise RuntimeError(f"init_runtime failed: {rknn_path}")
            runtimes.append(rt)
            buckets.append(BucketRuntime(lfr_frames=lfr_frames, runner=lambda x, _rt=rt: _rt.inference(inputs=[x])[0]))

        def _close() -> None:
            for rt in runtimes:
                rt.release()

        return cls(buckets, tokens, cmvn["neg_mean"], cmvn["inv_stddev"], close_fn=_close)

    def split_ranges(self, num_samples: int) -> list[tuple[int, int]]:
        cap = self.buckets[-1].max_samples
        k = max(1, math.ceil(num_samples / cap))
        step = math.ceil(num_samples / k)
        return [(a, min(num_samples, a + step)) for a in range(0, num_samples, step)] or [(0, 0)]

    def select_bucket(self, num_lfr_frames: int) -> BucketRuntime:
        for b in self.buckets:
            if num_lfr_frames <= b.lfr_frames:
                return b
        return self.buckets[-1]

    def _extract_ids(self, raw_out: np.ndarray, n_valid_out: int) -> np.ndarray:
        arr = np.asarray(raw_out)
        if arr.ndim == 3:
            return arr[0, :n_valid_out].argmax(axis=-1)
        return arr.reshape(-1)[:n_valid_out]

    def _decode_chunk(self, pcm_16k: np.ndarray) -> dict[str, Any]:
        if len(pcm_16k) < WIN:
            return {"language_tag": "", "emotion_tag": "", "event_tag": "", "itn_tag": "", "text": ""}
        fb = self._feature_fn(pcm_16k, SAMPLE_RATE)
        lfr = (apply_lfr(fb, LFR_M, LFR_N) + self.neg_mean) * self.inv_std
        bucket = self.select_bucket(len(lfr))
        n_valid = min(len(lfr), bucket.lfr_frames)
        n_valid_out = n_valid + 4

        ids = self._extract_ids(bucket.runner(pad_edge(lfr, bucket.lfr_frames)), n_valid_out)
        # NaN self-healing: if all 4 mandatory prefix tags collapse to 0 (ArgMax of NaN),
        # retry once with zero-padded tail frames.
        if len(ids) >= 4 and np.all(np.asarray(ids[:4], dtype=np.int64) == 0):
            ids = self._extract_ids(bucket.runner(pad_zero(lfr, bucket.lfr_frames)), n_valid_out)
        return decode_sensevoice_ids(ids, self.tokens)

    def transcribe_rich(self, pcm: np.ndarray, sr: int = SAMPLE_RATE) -> dict[str, Any]:
        pcm_16k = resample_linear_16k(pcm, sr)
        chunks = [self._decode_chunk(pcm_16k[a:b]) for a, b in self.split_ranges(len(pcm_16k))]
        first = chunks[0] if chunks else {}
        return {
            "language_tag": first.get("language_tag", ""),
            "emotion_tag": first.get("emotion_tag", ""),
            "event_tag": first.get("event_tag", ""),
            "itn_tag": first.get("itn_tag", ""),
            "text": " ".join(c["text"] for c in chunks if c.get("text")),
        }

    def transcribe(self, pcm: np.ndarray, sr: int = SAMPLE_RATE) -> str:
        return self.transcribe_rich(pcm, sr)["text"]

    def close(self) -> None:
        if callable(self._close_fn):
            self._close_fn()


def main() -> None:
    ap = argparse.ArgumentParser(description="Run SenseVoice-2024 RKNN inference on RK3588.")
    ap.add_argument("--model-dir", type=Path, default=Path(__file__).resolve().parent)
    ap.add_argument("--wav", type=Path, required=True, help="Input WAV/FLAC file.")
    ap.add_argument("--core", default="core012", choices=["auto", "core0", "core1", "core2", "core01", "core012"])
    args = ap.parse_args()

    import soundfile as sf

    wav, sr = sf.read(str(args.wav), dtype="float32")
    if wav.ndim == 2:
        wav = wav.mean(axis=-1)
    dur = len(wav) / float(sr)

    asr = SenseVoiceRknnASR.from_dir(args.model_dir, core=args.core)
    try:
        t0 = time.perf_counter()
        res = asr.transcribe_rich(wav, sr)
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
                **res,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()

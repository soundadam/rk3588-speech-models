"""Standalone zero-PyTorch / zero-NeMo RK3588 streaming & offline 8-speaker diarizer (Nemotron Sortformer).

Implements exact NeMo-equivalent STFT 128-mel extraction, `8x` frame-stacking `pre_encode`,
Arrival-Order Speaker Cache (AOSC) compression, incremental streaming (`NemotronStream`), and
NIST RTTM output using only `numpy`, `soundfile`, and `rknn-toolkit-lite2`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16000
NFFT = 512
WIN = 400
HOP = 160
NMEL = 128
SUB = 8
D = 512
NSPK = 8
PREEMPH = 0.97
LOG_GUARD = float(2.0**-24)
FRAME_S = 0.01

# AOSC speaker cache compression constants matching NeMo SortformerModules
PRED_THR = 0.25
BOOST_LATEST = 0.05
STRONG = 0.75
WEAK = 1.5
MIN_POS = 0.5
MAX_INDEX = 99999

STREAM_GEOMETRY = {"chunk_len": 20, "rc_len": 30, "fifo_len": 100, "update_period": 100}
DEFAULT_BUCKETS = (
    (264, "nemotron_diar_264_fp16.rknn"),
    (528, "nemotron_diar_528_fp16.rknn"),
)

StepRun = Callable[[np.ndarray, np.ndarray], np.ndarray]


@dataclass(frozen=True)
class DiarTurn:
    start_ms: int
    end_ms: int
    speaker: str
    overlap: float = 0.0

    def to_rttm(self, file_id: str = "audio") -> str:
        start_s = self.start_ms / 1000.0
        dur_s = (self.end_ms - self.start_ms) / 1000.0
        return f"SPEAKER {file_id} 1 {start_s:.3f} {dur_s:.3f} <NA> <NA> {self.speaker} <NA> <NA>"


@dataclass(frozen=True)
class NemotronBucket:
    tokens: int
    run: StepRun


@dataclass(frozen=True)
class NemotronFrontend:
    window: np.ndarray  # (400,) float32
    fb: np.ndarray  # (128, 257) float32
    pre_encode_w: np.ndarray  # (512, 1024) float32
    sil_emb: np.ndarray  # (512,) float32
    spkcache_len: int = 264
    chunk_len: int = 264
    num_spks: int = NSPK

    @classmethod
    def load(cls, path: str | Path) -> NemotronFrontend:
        z = np.load(path)
        return cls(
            window=np.asarray(z["window"], dtype=np.float32).reshape(-1),
            fb=np.asarray(z["fb"], dtype=np.float32).reshape(NMEL, NFFT // 2 + 1),
            pre_encode_w=np.asarray(z["pre_encode_w"], dtype=np.float32).reshape(D, NMEL * SUB),
            sil_emb=np.asarray(z["sil_emb"], dtype=np.float32).reshape(D),
            spkcache_len=int(z["spkcache_len"]) if "spkcache_len" in z else 264,
            chunk_len=int(z["chunk_len"]) if "chunk_len" in z else 264,
            num_spks=int(z["num_spks"]) if "num_spks" in z else NSPK,
        )


def resample_linear_16k(pcm: np.ndarray, sr: int) -> np.ndarray:
    x = np.ascontiguousarray(pcm, dtype=np.float32).reshape(-1)
    if sr == SAMPLE_RATE or len(x) == 0:
        return x
    out_len = max(1, round(len(x) * SAMPLE_RATE / sr))
    xp = np.linspace(0.0, 1.0, num=len(x), endpoint=False)
    xq = np.linspace(0.0, 1.0, num=out_len, endpoint=False)
    return np.interp(xq, xp, x).astype(np.float32)


def _win512(window: np.ndarray) -> np.ndarray:
    w = np.zeros(NFFT, dtype=np.float32)
    off = (NFFT - len(window)) // 2
    w[off : off + len(window)] = window
    return w


def _mel_frames(padded: np.ndarray, n_frames: int, window: np.ndarray, fb: np.ndarray) -> np.ndarray:
    if n_frames <= 0:
        return np.zeros((NMEL, 0), dtype=np.float32)
    padded = np.ascontiguousarray(padded, dtype=np.float32)
    stride = padded.strides[0]
    frames = np.lib.stride_tricks.as_strided(
        padded,
        shape=(n_frames, NFFT),
        strides=(HOP * stride, stride),
    )
    spec = np.fft.rfft(frames * _win512(window)[None, :], n=NFFT, axis=-1)
    power = (spec.real.astype(np.float32) ** 2) + (spec.imag.astype(np.float32) ** 2)
    return np.log(fb @ power.T + LOG_GUARD).astype(np.float32)


def _preemph(x: np.ndarray, prev: float | None) -> np.ndarray:
    pe = np.empty_like(x)
    if len(x):
        pe[0] = x[0] if prev is None else x[0] - PREEMPH * prev
        pe[1:] = x[1:] - PREEMPH * x[:-1]
    return pe


def mel_features(pcm_f32: np.ndarray, window: np.ndarray, fb: np.ndarray) -> np.ndarray:
    """NeMo-equivalent 128-dim log-mel: `(T_samples,) -> (128, T_max)` where `T_max = len(pcm) // 160`."""
    x = np.ascontiguousarray(pcm_f32, dtype=np.float32).reshape(-1)
    t_max = len(x) // HOP
    if t_max <= 0:
        return np.zeros((NMEL, 0), dtype=np.float32)
    pad = NFFT // 2
    padded = np.pad(_preemph(x, None), (pad, pad), mode="constant")
    return _mel_frames(padded, t_max, window, fb)


def pre_encode(mel: np.ndarray, pre_encode_w: np.ndarray) -> np.ndarray:
    """Stack 8 mel frames (80 ms) and apply `1024 -> 512` linear projection."""
    t_max = mel.shape[1]
    if t_max == 0:
        return np.zeros((0, D), dtype=np.float32)
    t_tok = (t_max + SUB - 1) // SUB
    pad_t = t_tok * SUB - t_max
    x = mel.T
    if pad_t:
        x = np.pad(x, ((0, pad_t), (0, 0)), mode="constant")
    stacked = x.reshape(t_tok, NMEL * SUB)
    return (stacked @ pre_encode_w.T).astype(np.float32)


def compress_spkcache(
    emb_seq: np.ndarray,
    preds: np.ndarray,
    sil_emb: np.ndarray,
    spkcache_len: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy Arrival-Order Speaker Cache (AOSC) compression matching NeMo `SortformerModules`."""
    n, s = preds.shape
    cap = spkcache_len
    ns = 1
    per_spk = cap // s - ns
    n_strong = math.floor(per_spk * STRONG)
    n_weak = math.floor(per_spk * WEAK)
    n_minpos = math.floor(per_spk * MIN_POS)

    q = preds.astype(np.float32)
    log_p = np.log(np.clip(q, PRED_THR, None))
    log_1p = np.log(np.clip(1.0 - q, PRED_THR, None))
    scores = log_p - log_1p + log_1p.sum(axis=1, keepdims=True) - math.log(0.5)

    is_speech = q > 0.5
    scores = np.where(is_speech, scores, -np.inf)
    is_pos = scores > 0.0
    pos_counts = is_pos.sum(axis=0, keepdims=True)
    is_nonpos_replace = (~is_pos) & is_speech & (pos_counts >= n_minpos)
    scores = np.where(is_nonpos_replace, -np.inf, scores)

    if BOOST_LATEST > 0.0 and n > cap:
        scores[cap:, :] += BOOST_LATEST

    for k_boost, scale_f in ((n_strong, 2.0), (n_weak, 1.0)):
        k = min(k_boost, n)
        if k <= 0:
            continue
        idx = np.argpartition(-scores, k - 1, axis=0)[:k, :]
        col_idx = np.arange(s)[None, :]
        scores[idx, col_idx] += scale_f * math.log(2.0)

    pad = np.full((ns, s), np.inf, dtype=np.float32)
    scores_pad = np.concatenate([scores, pad], axis=0)
    flat = scores_pad.T.reshape(-1)
    top = np.argpartition(-flat, cap - 1)[:cap]
    vals = flat[top]
    idx = np.where(vals != -np.inf, top, MAX_INDEX)
    idx.sort()
    is_disabled = idx == MAX_INDEX
    mod = idx % (n + ns)
    is_disabled = is_disabled | (mod >= n)
    safe = np.where(is_disabled, 0, mod)

    new_emb = emb_seq[safe].copy()
    new_emb[is_disabled] = sil_emb
    new_preds = preds[safe].copy()
    new_preds[is_disabled] = 0.0
    return new_emb, new_preds


def turns_from_activity(
    act: np.ndarray,
    frame_s: float = FRAME_S,
    *,
    threshold: float = 0.5,
    min_turn_ms: int = 250,
    end_ms: int | None = None,
    keep_slot_labels: bool = True,
) -> list[DiarTurn]:
    """Convert `[T_10ms, 8]` speaker probabilities into merged `DiarTurn` segments."""
    if act.size == 0:
        return []
    both = (act >= threshold).sum(axis=1) >= 2
    who = np.where(act.max(axis=1) >= threshold, act.argmax(axis=1), -1)
    runs: list[list[int]] = []
    for f, k in enumerate(who.tolist()):
        if runs and runs[-1][0] == k:
            runs[-1][2] = f + 1
        else:
            runs.append([k, f, f + 1])
    min_frames = max(1, round(min_turn_ms / 1000 / frame_s))
    merged: list[list[int]] = []
    for k, f0, f1 in (r for r in runs if r[0] >= 0):
        if (
            merged
            and f0 - merged[-1][2] < min_frames
            and (k == merged[-1][0] or f1 - f0 < min_frames)
        ):
            merged[-1][2] = f1
            continue
        merged.append([k, f0, f1])
    out = [r for r in merged if r[2] - r[1] >= min_frames]
    labels: dict[int, str] = {}
    turns: list[DiarTurn] = []
    for k, f0, f1 in out:
        lab = f"S{k}" if keep_slot_labels else labels.setdefault(k, f"S{len(labels)}")
        t0 = round(f0 * frame_s * 1000)
        t1 = round(f1 * frame_s * 1000)
        if end_ms is not None:
            t1 = min(t1, end_ms)
        if t1 > t0:
            ov = round(float(both[f0:f1].mean()), 3) if f1 > f0 else 0.0
            turns.append(DiarTurn(t0, t1, lab, ov))
    return turns


class StreamingNemotronDiarizer:
    """8-speaker Nemotron diarizer maintaining persistent AOSC speaker slots `S0..S7`."""

    def __init__(
        self,
        buckets: list[NemotronBucket],
        frontend: NemotronFrontend,
        *,
        spkcache_len: int | None = None,
        fifo_len: int = 0,
        chunk_len: int | None = None,
        rc_len: int = 0,
        update_period: int | None = None,
        threshold: float = 0.5,
        min_turn_ms: int = 250,
        close_fn=None,
    ) -> None:
        if not buckets:
            raise ValueError("at least one Nemotron RKNN bucket is required")
        self.buckets = sorted(buckets, key=lambda b: b.tokens)
        self.frontend = frontend
        self.spkcache_len = int(spkcache_len if spkcache_len is not None else frontend.spkcache_len)
        self.fifo_len = int(fifo_len)
        max_cap = self.buckets[-1].tokens
        default_chunk = int(chunk_len if chunk_len is not None else frontend.chunk_len)
        self.rc_len = int(rc_len)
        max_chunk = max(1, max_cap - self.spkcache_len - self.fifo_len - self.rc_len)
        if max_cap < self.spkcache_len + self.fifo_len + self.rc_len + 1:
            raise ValueError(
                f"largest bucket ({max_cap}) cannot fit spkcache ({self.spkcache_len}) "
                f"+ fifo ({self.fifo_len}) + chunk + rc ({self.rc_len})"
            )
        self.chunk_len = min(default_chunk, max_chunk)
        self.spkcache_update_period = int(update_period or self.chunk_len)
        self.stream_geometry: dict[str, int] = dict(STREAM_GEOMETRY)
        self.threshold = float(threshold)
        self.min_turn_ms = int(min_turn_ms)
        self._close_fn = close_fn
        self.reset()

    @classmethod
    def from_dir(cls, model_dir: str | Path, *, core: str = "core0") -> StreamingNemotronDiarizer:
        os.environ.setdefault("RKNN_LOG_LEVEL", "1")
        from rknnlite.api import RKNNLite

        root = Path(model_dir)
        frontend = NemotronFrontend.load(root / "frontend.npz")
        core_map = {
            "auto": RKNNLite.NPU_CORE_AUTO,
            "core0": RKNNLite.NPU_CORE_0,
            "core1": RKNNLite.NPU_CORE_1,
            "core2": RKNNLite.NPU_CORE_2,
            "core01": RKNNLite.NPU_CORE_0_1,
            "core012": RKNNLite.NPU_CORE_0_1_2,
        }
        mask = core_map[core]

        found: list[tuple[int, Path]] = []
        for side_dir in (root, root / "sidecars"):
            if not side_dir.is_dir():
                continue
            for side_path in sorted(side_dir.glob("*.model.json")):
                doc = json.loads(side_path.read_text(encoding="utf-8"))
                rknn_name = (doc.get("files") or {}).get("rknn")
                frames = doc.get("frames")
                if rknn_name and frames and (root / rknn_name).is_file():
                    found.append((int(frames), root / rknn_name))
            if found:
                break
        if not found:
            for tokens, fname in DEFAULT_BUCKETS:
                if (root / fname).is_file():
                    found.append((tokens, root / fname))
        if not found:
            raise FileNotFoundError(f"no Nemotron .rknn bucket files found in {root}")

        runtimes: list[RKNNLite] = []
        buckets: list[NemotronBucket] = []
        for tokens, rknn_path in sorted({t: p for t, p in found}.items()):
            rt = RKNNLite(verbose=False)
            if rt.load_rknn(str(rknn_path)) != 0:
                raise RuntimeError(f"load_rknn failed: {rknn_path}")
            if rt.init_runtime(core_mask=mask) != 0:
                raise RuntimeError(f"init_runtime failed: {rknn_path}")
            runtimes.append(rt)
            buckets.append(
                NemotronBucket(tokens=tokens, run=lambda x_in, m_in, _rt=rt: _rt.inference(inputs=[x_in, m_in])[0])
            )

        def _close() -> None:
            for rt in runtimes:
                rt.release()

        return cls(buckets, frontend, close_fn=_close)

    def reset(self) -> None:
        self._spkcache = np.zeros((0, D), dtype=np.float32)
        self._spkcache_preds: np.ndarray | None = None
        self._spkcache_compressed = False
        self._fifo = np.zeros((0, D), dtype=np.float32)
        self._fifo_preds: np.ndarray | None = None

    def _bucket(self, n_tokens: int) -> NemotronBucket:
        for b in self.buckets:
            if n_tokens <= b.tokens:
                return b
        return self.buckets[-1]

    def _step(self, chunk_embs: np.ndarray, rc_embs: np.ndarray | None = None) -> np.ndarray:
        s_len = len(self._spkcache)
        f_len = len(self._fifo)
        core_len = len(chunk_embs)
        rc = rc_embs if rc_embs is not None else np.zeros((0, D), dtype=np.float32)
        parts = [p for p in (self._spkcache, self._fifo, chunk_embs, rc) if len(p)]
        x_valid = np.concatenate(parts, axis=0)
        n_valid = len(x_valid)

        b = self._bucket(n_valid)
        x_in = np.zeros((1, b.tokens, D), dtype=np.float32)
        x_in[0, :n_valid] = x_valid
        mask = np.zeros((1, b.tokens), dtype=np.float32)
        mask[0, :n_valid] = 1.0

        p10_full = np.asarray(b.run(x_in, mask), dtype=np.float32)
        p10 = p10_full.reshape(b.tokens * SUB, self.frontend.num_spks)[: n_valid * SUB]
        p80 = p10.reshape(n_valid, SUB, self.frontend.num_spks).mean(axis=1)

        core_end = s_len + f_len + core_len
        fifo_preds_cur = p80[s_len : s_len + f_len]
        core_preds = p80[s_len + f_len : core_end]

        self._fifo = np.concatenate([self._fifo, chunk_embs], axis=0) if f_len else chunk_embs.copy()
        self._fifo_preds = np.concatenate([fifo_preds_cur, core_preds], axis=0) if f_len else core_preds.copy()

        if f_len + core_len > self.fifo_len:
            pop_n = max(self.spkcache_update_period, core_len - self.fifo_len + f_len)
            pop_n = min(pop_n, f_len + core_len)
            pop_embs = self._fifo[:pop_n]
            pop_preds = self._fifo_preds[:pop_n]
            self._fifo = self._fifo[pop_n:]
            self._fifo_preds = self._fifo_preds[pop_n:]

            self._spkcache = np.concatenate([self._spkcache, pop_embs], axis=0) if s_len else pop_embs.copy()
            if self._spkcache_compressed and self._spkcache_preds is not None:
                self._spkcache_preds = np.concatenate([self._spkcache_preds, pop_preds], axis=0)
            else:
                prev_s = p80[:s_len]
                self._spkcache_preds = np.concatenate([prev_s, pop_preds], axis=0) if s_len else pop_preds.copy()

            if len(self._spkcache) > self.spkcache_len:
                self._spkcache, self._spkcache_preds = compress_spkcache(
                    self._spkcache,
                    self._spkcache_preds,
                    self.frontend.sil_emb,
                    self.spkcache_len,
                )
                self._spkcache_compressed = True

        return p10[(s_len + f_len) * SUB : core_end * SUB]

    def stream(self, **geometry: int) -> NemotronStream:
        g = {**self.stream_geometry, **geometry}
        return NemotronStream(self.buckets, self.frontend, **g)

    def activity(self, pcm: np.ndarray, sr: int = SAMPLE_RATE) -> tuple[np.ndarray, float]:
        pcm_16k = resample_linear_16k(pcm, sr)
        mel = mel_features(pcm_16k, self.frontend.window, self.frontend.fb)
        t_max = mel.shape[1]
        if t_max == 0:
            return np.zeros((0, self.frontend.num_spks), dtype=np.float32), FRAME_S
        embs = pre_encode(mel, self.frontend.pre_encode_w)
        out_chunks = []
        c, r = self.chunk_len, self.rc_len
        for off in range(0, len(embs), c):
            rc = embs[off + c : off + c + r] if r else None
            out_chunks.append(self._step(embs[off : off + c], rc))
        act = np.concatenate(out_chunks, axis=0)[:t_max]
        return act, FRAME_S

    def diarize(self, pcm: np.ndarray, sr: int = SAMPLE_RATE) -> list[DiarTurn]:
        pcm_16k = resample_linear_16k(pcm, sr)
        if len(pcm_16k) == 0:
            return []
        act, frame_s = self.activity(pcm_16k, SAMPLE_RATE)
        total_ms = round(len(pcm_16k) * 1000 / SAMPLE_RATE)
        return turns_from_activity(
            act,
            frame_s,
            threshold=self.threshold,
            min_turn_ms=self.min_turn_ms,
            end_ms=total_ms,
            keep_slot_labels=True,
        )

    def close(self) -> None:
        if callable(self._close_fn):
            self._close_fn()


class NemotronStream(StreamingNemotronDiarizer):
    """Incremental 16 kHz audio stream (`push` + `finish`) emitting 10 ms `[n, 8]` probabilities."""

    def __init__(
        self,
        buckets: list[NemotronBucket],
        frontend: NemotronFrontend,
        *,
        chunk_len: int = 20,
        rc_len: int = 30,
        fifo_len: int = 100,
        update_period: int = 100,
        spkcache_len: int | None = None,
    ) -> None:
        super().__init__(
            buckets,
            frontend,
            spkcache_len=spkcache_len,
            fifo_len=fifo_len,
            chunk_len=chunk_len,
            rc_len=rc_len,
            update_period=update_period,
        )
        self._n = 0
        self._last: float | None = None
        self._pad = np.zeros(NFFT // 2, dtype=np.float32)
        self._p0 = 0
        self._j = 0
        self._mel = np.zeros((0, NMEL), dtype=np.float32)
        self._tok = np.zeros((0, D), dtype=np.float32)
        self._out = 0
        self._done = False

    def _mel_upto(self, n_frames: int) -> None:
        k = n_frames - self._j
        if k <= 0:
            return
        a = self._j * HOP - self._p0
        mel = _mel_frames(self._pad[a:], k, self.frontend.window, self.frontend.fb)
        self._j = n_frames
        cut = self._j * HOP - self._p0
        self._pad, self._p0 = self._pad[cut:], self._p0 + cut
        self._mel = np.concatenate([self._mel, mel.T], axis=0)

    def _tokens(self, final: bool) -> None:
        n = len(self._mel) // SUB * SUB
        if final and len(self._mel) % SUB:
            n = len(self._mel)
        if n == 0:
            return
        emb = pre_encode(self._mel[:n].T, self.frontend.pre_encode_w)
        self._mel = self._mel[n:]
        self._tok = np.concatenate([self._tok, emb], axis=0)

    def _run_ready(self, final: bool) -> np.ndarray:
        c, r = self.chunk_len, self.rc_len
        out = []
        while len(self._tok) >= c + r or (final and len(self._tok)):
            out.append(self._step(self._tok[:c], self._tok[c : c + r]))
            self._tok = self._tok[c:]
        if not out:
            return np.zeros((0, self.frontend.num_spks), dtype=np.float32)
        p = np.concatenate(out, axis=0)
        if final:
            p = p[: max(0, self._n // HOP - self._out)]
        self._out += len(p)
        return p

    def push(self, pcm_16k: np.ndarray) -> np.ndarray:
        if self._done:
            raise ValueError("stream is already finished")
        x = np.ascontiguousarray(pcm_16k, dtype=np.float32).reshape(-1)
        if len(x):
            self._pad = np.concatenate([self._pad, _preemph(x, self._last)])
            self._last = float(x[-1])
            self._n += len(x)
        ready = max(0, (self._n - NFFT // 2) // HOP + 1) if self._n >= NFFT // 2 else 0
        self._mel_upto(ready)
        self._tokens(final=False)
        return self._run_ready(final=False)

    def finish(self) -> np.ndarray:
        if self._done:
            return np.zeros((0, self.frontend.num_spks), dtype=np.float32)
        self._done = True
        self._pad = np.concatenate([self._pad, np.zeros(NFFT // 2, dtype=np.float32)])
        self._mel_upto(self._n // HOP)
        self._tokens(final=True)
        return self._run_ready(final=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Nemotron-3-Diarization on RK3588 NPU.")
    ap.add_argument("--model-dir", type=Path, default=Path(__file__).resolve().parent)
    ap.add_argument("--wav", type=Path, required=True, help="Input WAV/FLAC audio file.")
    ap.add_argument("--mode", default="offline", choices=["offline", "streaming"])
    ap.add_argument("--core", default="core0", choices=["auto", "core0", "core1", "core2", "core01", "core012"])
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--min-turn-ms", type=int, default=250)
    ap.add_argument("--out-rttm", type=Path, default=None, help="Optional output RTTM file path.")
    args = ap.parse_args()

    import soundfile as sf

    wav, sr = sf.read(str(args.wav), dtype="float32")
    if wav.ndim == 2:
        wav = wav.mean(axis=-1)
    pcm_16k = resample_linear_16k(wav, sr)
    dur = len(pcm_16k) / float(SAMPLE_RATE)

    diar = StreamingNemotronDiarizer.from_dir(args.model_dir, core=args.core)
    diar.threshold = args.threshold
    diar.min_turn_ms = args.min_turn_ms
    try:
        t0 = time.perf_counter()
        if args.mode == "offline":
            turns = diar.diarize(pcm_16k, SAMPLE_RATE)
        else:
            st = diar.stream()
            parts = []
            step_samples = int(0.5 * SAMPLE_RATE)
            for pos in range(0, len(pcm_16k), step_samples):
                p = st.push(pcm_16k[pos : pos + step_samples])
                if len(p):
                    parts.append(p)
            tail = st.finish()
            if len(tail):
                parts.append(tail)
            act = np.concatenate(parts, axis=0) if parts else np.zeros((0, NSPK), dtype=np.float32)
            turns = turns_from_activity(
                act,
                FRAME_S,
                threshold=args.threshold,
                min_turn_ms=args.min_turn_ms,
                end_ms=round(dur * 1000),
                keep_slot_labels=True,
            )
        dt = time.perf_counter() - t0
    finally:
        diar.close()

    file_id = args.wav.stem
    if args.out_rttm is not None:
        rttm_lines = [t.to_rttm(file_id) for t in turns]
        args.out_rttm.write_text("\n".join(rttm_lines) + ("\n" if rttm_lines else ""), encoding="utf-8")

    print(
        json.dumps(
            {
                "wav": str(args.wav),
                "mode": args.mode,
                "duration_s": round(dur, 3),
                "latency_s": round(dt, 3),
                "rtf": round(dt / max(dur, 1e-3), 4),
                "num_turns": len(turns),
                "turns": [t.__dict__ for t in turns],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

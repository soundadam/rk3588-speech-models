"""Standalone RK3588 inference & benchmark CLI for Qwen3-ASR-1.7B (RKNN 8s encoder + RKLLM 1.3.1 decoder).

Runtime dependencies on RK3588 board:
    pip install numpy soundfile rknn-toolkit-lite2
    # Recommended (exact silicon-verified mel extractor):
    pip install transformers
    # Download Rockchip librkllmrt.so (release-v1.3.1):
    curl -fL -o librkllmrt.so \
      https://raw.githubusercontent.com/airockchip/rknn-llm/release-v1.3.1/rkllm-runtime/Linux/librkllm_api/aarch64/librkllmrt.so
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
from rkllm_binding import (
    LLMCallState,
    RKLLMInferMode,
    RKLLMInferParam,
    RKLLMInput,
    RKLLMInputType,
    RKLLMRuntime131,
)

SAMPLE_RATE = 16000
N_FFT = 400
HOP_LENGTH = 160
N_MELS = 128

DEFAULT_ENCODER_NAME = "qwen3_audio_8s_fp16.rknn"
DEFAULT_LLM_CANDIDATES = (
    "qwen3_asr_1.7b_w8a8_g128_ctx1024_c3.rkllm",
    "qwen3_asr_1.7b_w8a8_g128_normal_ctx1024_c3.rkllm",
)
_EVAL_TOK_RE = re.compile(r"[\u4e00-\u9fff]|[a-z0-9']+")


def resample_linear_16k(pcm: np.ndarray, sr: int) -> np.ndarray:
    """Resample mono float32 audio to 16 kHz if input rate differs."""
    x = np.ascontiguousarray(pcm, dtype=np.float32).reshape(-1)
    if sr == SAMPLE_RATE or len(x) == 0:
        return x
    out_len = max(1, round(len(x) * SAMPLE_RATE / sr))
    xp = np.linspace(0.0, 1.0, num=len(x), endpoint=False)
    xq = np.linspace(0.0, 1.0, num=out_len, endpoint=False)
    return np.interp(xq, xp, x).astype(np.float32)


def _hz_to_mel_slaney(freq_hz: np.ndarray | float) -> np.ndarray | float:
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0
    arr = np.asarray(freq_hz, dtype=np.float64)
    mels = arr / f_sp
    above = arr >= min_log_hz
    if np.any(above):
        mels = np.where(above, min_log_mel + np.log(np.maximum(arr, 1e-12) / min_log_hz) / logstep, mels)
    return float(mels) if np.ndim(freq_hz) == 0 else mels


def _mel_to_hz_slaney(mels: np.ndarray) -> np.ndarray:
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0
    freqs = f_sp * mels
    above = mels >= min_log_mel
    return np.where(above, min_log_hz * np.exp(logstep * (mels - min_log_mel)), freqs)


def build_slaney_mel_filters(sr: int = SAMPLE_RATE, n_fft: int = N_FFT, n_mels: int = N_MELS) -> np.ndarray:
    """Build `(n_fft // 2 + 1, n_mels)` Slaney-normalized mel filterbank matching WhisperFeatureExtractor."""
    fft_freqs = np.linspace(0.0, sr / 2.0, n_fft // 2 + 1, dtype=np.float64)
    mel_min = float(_hz_to_mel_slaney(0.0))
    mel_max = float(_hz_to_mel_slaney(sr / 2.0))
    mel_pts = np.linspace(mel_min, mel_max, n_mels + 2, dtype=np.float64)
    filter_freqs = _mel_to_hz_slaney(mel_pts)
    fdiff = np.diff(filter_freqs)
    ramps = np.subtract.outer(filter_freqs, fft_freqs)
    lower = -ramps[:-2] / fdiff[:-1, None]
    upper = ramps[2:] / fdiff[1:, None]
    weights = np.maximum(0.0, np.minimum(lower, upper))
    enorm = 2.0 / (filter_freqs[2 : n_mels + 2] - filter_freqs[:n_mels])
    weights *= enorm[:, None]
    return weights.T.astype(np.float32)


_SLANEY_FILTERS_128: np.ndarray | None = None


def numpy_whisper_log_mel_128(pcm_16k: np.ndarray) -> tuple[np.ndarray, int]:
    """Pure-NumPy 128-bin Whisper log-mel fallback when `transformers` is not installed.

    Note: The 115-utterance RK3588 silicon benchmark (`17.83%` CER) was validated with
    `transformers.WhisperFeatureExtractor` (`--mel-backend transformers`, selected automatically
    when `transformers` is installed). This pure-NumPy implementation reproduces the same
    Slaney filterbank, periodic Hann STFT (`n_fft=400, hop=160`), and dynamic-range log10 clamp.
    """
    global _SLANEY_FILTERS_128
    if _SLANEY_FILTERS_128 is None:
        _SLANEY_FILTERS_128 = build_slaney_mel_filters()

    x = np.ascontiguousarray(pcm_16k, dtype=np.float32).reshape(-1)
    feat_len = len(x) // HOP_LENGTH
    min_samples = max(30 * SAMPLE_RATE, math.ceil(max(len(x), 1) / SAMPLE_RATE) * SAMPLE_RATE)
    if len(x) < min_samples:
        x_pad = np.zeros(min_samples, dtype=np.float32)
        x_pad[: len(x)] = x
    else:
        x_pad = x

    pad = N_FFT // 2
    reflected = np.pad(x_pad, (pad, pad), mode="reflect")
    n_frames = 1 + (len(reflected) - N_FFT) // HOP_LENGTH
    stride = reflected.strides[0]
    frames = np.lib.stride_tricks.as_strided(
        reflected,
        shape=(n_frames, N_FFT),
        strides=(HOP_LENGTH * stride, stride),
    )
    window = (0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(N_FFT, dtype=np.float64) / N_FFT))).astype(np.float32)
    spec = np.fft.rfft(frames * window[None, :], n=N_FFT, axis=-1)
    magnitudes = (spec.real.astype(np.float32) ** 2 + spec.imag.astype(np.float32) ** 2)[:-1]
    mel_spec = _SLANEY_FILTERS_128.T @ magnitudes.T
    log_spec = np.log10(np.maximum(mel_spec, 1e-10))
    log_spec = np.maximum(log_spec, log_spec.max() - 8.0)
    log_spec = ((log_spec + 4.0) / 4.0).astype(np.float32)
    return log_spec, max(1, feat_len)


def chunk_out_len(length: int) -> int:
    v = int(length)
    v = (v + 1) // 2
    v = (v + 1) // 2
    v = (v + 1) // 2
    return v


def pack_windows(mel: np.ndarray, feat_len: int, n_chunks: int = 8) -> list[tuple[np.ndarray, np.ndarray, int]]:
    """Pack `(128, L)` mel frames into `n_chunks x 100` static windows + FP16-safe additive masks."""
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


def parse_asr_output(raw: str) -> tuple[str, str]:
    """Split Qwen3-ASR output `language <Lang><asr_text><Transcript>` into `(language, text)`."""
    if "<asr_text>" in raw:
        lang_part, text = raw.split("<asr_text>", 1)
        return lang_part.replace("language", "").strip(), text.strip()
    return "", raw.strip()


def _eval_tokens(text: str) -> list[str]:
    cleaned = re.sub(r"<\|[^|]+\|>", "", text or "")
    cleaned = re.sub(r"<[^>]+>", "", cleaned)
    return _EVAL_TOK_RE.findall(cleaned.lower())


def _edit_distance(a: list[str], b: list[str]) -> int:
    m, n = len(a), len(b)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev, dp[0] = dp[0], i
        ai = a[i - 1]
        for j in range(1, n + 1):
            tmp = dp[j]
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + (0 if ai == b[j - 1] else 1))
            prev = tmp
    return dp[n]


class _ResultCollector:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.parts: list[str] = []
        self.error = False
        self.perf: dict[str, Any] = {}

    def __call__(self, result_ptr, _userdata_ptr, state_enum: int) -> int:
        state = LLMCallState(state_enum)
        res = result_ptr.contents
        if state == LLMCallState.RKLLM_RUN_NORMAL and res.text:
            self.parts.append(res.text.decode("utf-8", errors="ignore"))
        elif state == LLMCallState.RKLLM_RUN_FINISH:
            p = res.perf
            self.perf = {
                "prefill_ms": round(p.prefill_time_ms, 1),
                "prefill_tokens": int(p.prefill_tokens),
                "generate_ms": round(p.generate_time_ms, 1),
                "generate_tokens": int(p.generate_tokens),
                "memory_mb": round(p.memory_usage_mb, 1),
            }
        elif state == LLMCallState.RKLLM_RUN_ERROR:
            self.error = True
        return 0

    @property
    def text(self) -> str:
        return "".join(self.parts)


class Qwen3AsrRK3588:
    """End-to-end RK3588 recognizer pairing 8s FP16 RKNN audio encoder with W8A8_G128 RKLLM 1.3.1."""

    def __init__(
        self,
        model_dir: str | Path,
        *,
        encoder_path: str | Path | None = None,
        llm_path: str | Path | None = None,
        rkllm_lib: str | Path | None = None,
        n_chunks: int = 8,
        enc_core: str = "core012",
        max_context: int = 1024,
        max_new_tokens: int = 256,
        force_language: str | None = None,
        embed_flash: bool = True,
        mel_backend: str = "auto",
    ) -> None:
        os.environ.setdefault("RKLLM_LOG_LEVEL", "1")
        os.environ.setdefault("RKNN_LOG_LEVEL", "1")
        from rknnlite.api import RKNNLite

        root = Path(model_dir)
        self.model_dir = root
        self.n_chunks = n_chunks
        self.max_new_tokens = max_new_tokens
        self.force_language = force_language

        enc_file = Path(encoder_path) if encoder_path else root / DEFAULT_ENCODER_NAME
        if not enc_file.is_file():
            raise FileNotFoundError(f"audio encoder RKNN not found: {enc_file}")

        llm_file: Path | None = Path(llm_path) if llm_path else None
        if llm_file is None:
            for cand in DEFAULT_LLM_CANDIDATES:
                if (root / cand).is_file():
                    llm_file = root / cand
                    break
        if llm_file is None or not llm_file.is_file():
            raise FileNotFoundError(
                f"RKLLM model not found in {root} (expected one of {DEFAULT_LLM_CANDIDATES})"
            )

        self._fe = None
        if mel_backend in ("auto", "transformers"):
            try:
                from transformers import WhisperFeatureExtractor

                self._fe = WhisperFeatureExtractor.from_pretrained(str(root))
                self.mel_backend = "transformers"
            except Exception:
                if mel_backend == "transformers":
                    raise
                self.mel_backend = "numpy"
        else:
            self.mel_backend = "numpy"

        core_map = {
            "core0": RKNNLite.NPU_CORE_0,
            "core1": RKNNLite.NPU_CORE_1,
            "core2": RKNNLite.NPU_CORE_2,
            "core012": RKNNLite.NPU_CORE_0_1_2,
        }
        self._enc = RKNNLite(verbose=False)
        if self._enc.load_rknn(str(enc_file)) != 0:
            raise RuntimeError(f"load_rknn failed: {enc_file}")
        if self._enc.init_runtime(core_mask=core_map[enc_core]) != 0:
            raise RuntimeError(f"init_runtime failed: {enc_file}")

        self._collector = _ResultCollector()
        self._rkllm = RKLLMRuntime131(rkllm_lib, search_dir=root)
        param = self._rkllm.create_default_param()
        param.model_path = str(llm_file).encode("utf-8")
        param.max_context_len = max_context
        param.max_new_tokens = max_new_tokens
        param.top_k = 1
        param.skip_special_token = True
        param.extend_param.base_domain_id = 1
        param.extend_param.embed_flash = 1 if embed_flash else 0
        param.extend_param.enabled_cpus_num = 4
        param.extend_param.enabled_cpus_mask = (1 << 4) | (1 << 5) | (1 << 6) | (1 << 7)
        self._rkllm.init(param, self._collector)

        sys_prompt = "<|im_start|>system\n<|im_end|>\n"
        prefix = "<|im_start|>user\n"
        postfix = "<|im_end|>\n<|im_start|>assistant\n"
        if force_language:
            postfix += f"language {force_language}<asr_text>"
        self._rkllm.set_chat_template(sys_prompt, prefix, postfix)

    def _extract_mel(self, pcm_16k: np.ndarray) -> tuple[np.ndarray, int]:
        if self._fe is not None:
            dur = len(pcm_16k) / float(SAMPLE_RATE)
            req_s = max(30, math.ceil(dur))
            if req_s > self._fe.chunk_length:
                self._fe.chunk_length = req_s
                self._fe.n_samples = req_s * SAMPLE_RATE
                self._fe.nb_max_frames = self._fe.n_samples // self._fe.hop_length
            out = self._fe(pcm_16k, sampling_rate=SAMPLE_RATE, return_attention_mask=True, return_tensors="np")
            mel = out["input_features"][0].astype(np.float32)
            flen = int(out["attention_mask"][0].sum())
            return mel, flen
        return numpy_whisper_log_mel_128(pcm_16k)

    def transcribe(self, pcm: np.ndarray, sr: int = SAMPLE_RATE) -> dict[str, Any]:
        pcm_16k = resample_linear_16k(pcm, sr)
        dur = len(pcm_16k) / float(SAMPLE_RATE)

        t0 = time.perf_counter()
        mel, flen = self._extract_mel(pcm_16k)
        mel_s = time.perf_counter() - t0

        t1 = time.perf_counter()
        parts = []
        for ch, mk, vt in pack_windows(mel, flen, self.n_chunks):
            y = self._enc.inference(inputs=[ch, mk])[0]
            parts.append(y[0, :vt])
        audio_feats = np.ascontiguousarray(np.concatenate(parts, axis=0), dtype=np.float32)
        enc_s = time.perf_counter() - t1

        t2 = time.perf_counter()
        self._collector.reset()
        inp = RKLLMInput()
        inp.role = b"user"
        inp.enable_thinking = False
        inp.input_type = RKLLMInputType.RKLLM_INPUT_MULTIMODAL
        flat = np.ascontiguousarray(audio_feats.reshape(-1), dtype=np.float32)
        inp.multimodal_input.prompt = b"<audio>"
        inp.multimodal_input.audio.audio_embed = flat.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        inp.multimodal_input.audio.n_audio_tokens = audio_feats.shape[0]
        inp.multimodal_input.audio.n_audio = 1
        inp.multimodal_input.audio.audio_start = b"<|audio_start|>"
        inp.multimodal_input.audio.audio_end = b"<|audio_end|>"
        inp.multimodal_input.audio.audio_content = b"<|audio_pad|>"

        infer_param = RKLLMInferParam()
        infer_param.mode = RKLLMInferMode.RKLLM_INFER_GENERATE
        infer_param.keep_history = 0
        infer_param.max_new_tokens = self.max_new_tokens
        self._rkllm.run(inp, infer_param)
        llm_s = time.perf_counter() - t2

        raw = self._collector.text
        if self.force_language:
            lang, text = self.force_language, raw.strip()
        else:
            lang, text = parse_asr_output(raw)

        total_s = mel_s + enc_s + llm_s
        return {
            "duration_s": round(dur, 3),
            "mel_s": round(mel_s, 3),
            "encoder_s": round(enc_s, 3),
            "decoder_s": round(llm_s, 3),
            "total_s": round(total_s, 3),
            "rtf": round(total_s / max(dur, 1e-3), 4),
            "language": lang,
            "text": text,
            "mel_backend": self.mel_backend,
            "error": self._collector.error,
            "perf": self._collector.perf,
        }

    def close(self) -> None:
        self._enc.release()
        self._rkllm.destroy()


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Qwen3-ASR-1.7B on RK3588 (RKNN + RKLLM 1.3.1).")
    ap.add_argument("--model-dir", type=Path, default=Path(__file__).resolve().parent)
    ap.add_argument("--encoder", type=Path, default=None, help="Optional explicit audio encoder .rknn path.")
    ap.add_argument("--llm", type=Path, default=None, help="Optional explicit decoder .rkllm path.")
    ap.add_argument("--rkllm-lib", type=Path, default=None, help="Optional path to librkllmrt.so v1.3.1.")
    ap.add_argument("--wav", type=Path, nargs="*", default=None, help="One or more audio files to transcribe.")
    ap.add_argument("--manifest", type=Path, default=None, help="Optional JSON manifest `[{'id', 'ref'}]` for CER eval.")
    ap.add_argument("--wav-dir", type=Path, default=None, help="Directory containing `<id>.wav` for --manifest.")
    ap.add_argument("--language", default=None, help="Optional forced language (e.g., Chinese, English).")
    ap.add_argument("--enc-core", default="core012", choices=["core0", "core1", "core2", "core012"])
    ap.add_argument("--max-context", type=int, default=1024)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--no-embed-flash", action="store_true", help="Keep LLM token embeddings in DRAM instead of flash.")
    ap.add_argument("--mel-backend", default="auto", choices=["auto", "transformers", "numpy"])
    ap.add_argument("--out", type=Path, default=None, help="Optional JSON output path.")
    args = ap.parse_args()

    if not args.wav and not args.manifest:
        ap.error("provide --wav <file...> and/or --manifest <manifest.json>")

    import soundfile as sf

    engine = Qwen3AsrRK3588(
        args.model_dir,
        encoder_path=args.encoder,
        llm_path=args.llm,
        rkllm_lib=args.rkllm_lib,
        enc_core=args.enc_core,
        max_context=args.max_context,
        max_new_tokens=args.max_new_tokens,
        force_language=args.language,
        embed_flash=not args.no_embed_flash,
        mel_backend=args.mel_backend,
    )

    report: dict[str, Any] = {}
    try:
        if args.wav:
            wav_results = []
            for p in args.wav:
                wav, sr = sf.read(str(p), dtype="float32")
                if wav.ndim == 2:
                    wav = wav.mean(axis=-1)
                res = engine.transcribe(wav, sr)
                res["wav"] = str(p)
                wav_results.append(res)
                print(json.dumps(res, ensure_ascii=False), flush=True)
            report["utterances"] = wav_results

        if args.manifest:
            items = json.loads(args.manifest.read_text(encoding="utf-8"))
            wav_root = args.wav_dir or args.manifest.parent
            tot_dur = tot_time = 0.0
            tot_ed = tot_ref = 0
            preds: dict[str, str] = {}
            for item in items:
                wav_p = Path(item["wav"]) if "wav" in item else wav_root / f"{item['id']}.wav"
                wav, sr = sf.read(str(wav_p), dtype="float32")
                if wav.ndim == 2:
                    wav = wav.mean(axis=-1)
                res = engine.transcribe(wav, sr)
                tot_dur += res["duration_s"]
                tot_time += res["total_s"]
                ref_toks = _eval_tokens(item["ref"])
                hyp_toks = _eval_tokens(res["text"])
                tot_ed += _edit_distance(ref_toks, hyp_toks)
                tot_ref += len(ref_toks)
                preds[item["id"]] = res["text"]
            summary = {
                "n_utts": len(items),
                "audio_s": round(tot_dur, 2),
                "wall_s": round(tot_time, 2),
                "rtf": round(tot_time / max(tot_dur, 1e-3), 4),
                "cer_pct": round(100.0 * tot_ed / max(tot_ref, 1), 2),
            }
            print(json.dumps(summary, ensure_ascii=False), flush=True)
            report["benchmark"] = {**summary, "predictions": preds}
    finally:
        engine.close()

    if args.out is not None:
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

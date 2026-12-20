"""Exact ctypes Python binding for Rockchip `librkllmrt.so` v1.3.1 (`rkllm.h` release-v1.3.1)."""

from __future__ import annotations

import ctypes
import os
from enum import IntEnum
from pathlib import Path

DEFAULT_LIB_CANDIDATES = (
    "librkllmrt.so",
    "librkllmrt.so.1.3.1",
    "/usr/lib/librkllmrt.so",
    "/usr/local/lib/librkllmrt.so",
)


class LLMCallState(IntEnum):
    RKLLM_RUN_NORMAL = 0
    RKLLM_RUN_WAITING = 1
    RKLLM_RUN_FINISH = 2
    RKLLM_RUN_ERROR = 3


class RKLLMInputType(IntEnum):
    RKLLM_INPUT_PROMPT = 0
    RKLLM_INPUT_TOKEN = 1
    RKLLM_INPUT_EMBED = 2
    RKLLM_INPUT_MULTIMODAL = 3


class RKLLMInferMode(IntEnum):
    RKLLM_INFER_GENERATE = 0
    RKLLM_INFER_GET_LAST_HIDDEN_LAYER = 1
    RKLLM_INFER_GET_LOGITS = 2


class RKLLMExtendParam(ctypes.Structure):
    _fields_ = [
        ("base_domain_id", ctypes.c_int32),
        ("embed_flash", ctypes.c_int8),
        ("enabled_cpus_num", ctypes.c_int8),
        ("enabled_cpus_mask", ctypes.c_uint32),
        ("n_batch", ctypes.c_uint8),
        ("use_cross_attn", ctypes.c_int8),
        ("reserved", ctypes.c_uint8 * 104),
    ]


class RKLLMParam(ctypes.Structure):
    _fields_ = [
        ("model_path", ctypes.c_char_p),
        ("max_context_len", ctypes.c_int32),
        ("max_new_tokens", ctypes.c_int32),
        ("top_k", ctypes.c_int32),
        ("n_keep", ctypes.c_int32),
        ("top_p", ctypes.c_float),
        ("temperature", ctypes.c_float),
        ("repeat_penalty", ctypes.c_float),
        ("frequency_penalty", ctypes.c_float),
        ("presence_penalty", ctypes.c_float),
        ("mirostat", ctypes.c_int32),
        ("mirostat_tau", ctypes.c_float),
        ("mirostat_eta", ctypes.c_float),
        ("skip_special_token", ctypes.c_bool),
        ("ignore_eos_token", ctypes.c_bool),
        ("is_async", ctypes.c_bool),
        ("extend_param", RKLLMExtendParam),
    ]


class RKLLMEmbedInput(ctypes.Structure):
    _fields_ = [("embed", ctypes.POINTER(ctypes.c_float)), ("n_tokens", ctypes.c_size_t)]


class RKLLMTokenInput(ctypes.Structure):
    _fields_ = [("input_ids", ctypes.POINTER(ctypes.c_int32)), ("n_tokens", ctypes.c_size_t)]


class RKLLMImageInput(ctypes.Structure):
    _fields_ = [
        ("image_embed", ctypes.POINTER(ctypes.c_float)),
        ("n_image_tokens", ctypes.c_size_t),
        ("n_image", ctypes.c_size_t),
        ("image_start", ctypes.c_char_p),
        ("image_end", ctypes.c_char_p),
        ("image_content", ctypes.c_char_p),
        ("image_width", ctypes.c_size_t),
        ("image_height", ctypes.c_size_t),
    ]


class RKLLMVideoInput(ctypes.Structure):
    _fields_ = [
        ("video_embed", ctypes.POINTER(ctypes.c_float)),
        ("n_frame_tokens", ctypes.c_size_t),
        ("n_frame_per_video", ctypes.c_size_t),
        ("n_video", ctypes.c_size_t),
        ("video_start", ctypes.c_char_p),
        ("video_end", ctypes.c_char_p),
        ("video_content", ctypes.c_char_p),
        ("frame_width", ctypes.c_size_t),
        ("frame_height", ctypes.c_size_t),
    ]


class RKLLMAudioInput(ctypes.Structure):
    _fields_ = [
        ("audio_embed", ctypes.POINTER(ctypes.c_float)),
        ("n_audio_tokens", ctypes.c_size_t),
        ("n_audio", ctypes.c_size_t),
        ("audio_start", ctypes.c_char_p),
        ("audio_end", ctypes.c_char_p),
        ("audio_content", ctypes.c_char_p),
    ]


class RKLLMMultiModalInput(ctypes.Structure):
    _fields_ = [
        ("prompt", ctypes.c_char_p),
        ("image", RKLLMImageInput),
        ("video", RKLLMVideoInput),
        ("audio", RKLLMAudioInput),
    ]


class _RKLLMInputUnion(ctypes.Union):
    _fields_ = [
        ("prompt_input", ctypes.c_char_p),
        ("embed_input", RKLLMEmbedInput),
        ("token_input", RKLLMTokenInput),
        ("multimodal_input", RKLLMMultiModalInput),
    ]


class RKLLMInput(ctypes.Structure):
    _anonymous_ = ("_u",)
    _fields_ = [
        ("role", ctypes.c_char_p),
        ("enable_thinking", ctypes.c_bool),
        ("input_type", ctypes.c_int),
        ("_u", _RKLLMInputUnion),
    ]


class RKLLMInferParam(ctypes.Structure):
    _fields_ = [
        ("mode", ctypes.c_int),
        ("lora_params", ctypes.c_void_p),
        ("prompt_cache_params", ctypes.c_void_p),
        ("sampling_params", ctypes.c_void_p),
        ("keep_history", ctypes.c_int),
        ("max_new_tokens", ctypes.c_int32),
    ]


class RKLLMResultLastHiddenLayer(ctypes.Structure):
    _fields_ = [
        ("hidden_states", ctypes.POINTER(ctypes.c_float)),
        ("embd_size", ctypes.c_int),
        ("num_tokens", ctypes.c_int),
    ]


class RKLLMResultLogits(ctypes.Structure):
    _fields_ = [
        ("logits", ctypes.POINTER(ctypes.c_float)),
        ("vocab_size", ctypes.c_int),
        ("num_tokens", ctypes.c_int),
    ]


class RKLLMPerfStat(ctypes.Structure):
    _fields_ = [
        ("prefill_time_ms", ctypes.c_float),
        ("prefill_tokens", ctypes.c_int),
        ("generate_time_ms", ctypes.c_float),
        ("generate_tokens", ctypes.c_int),
        ("memory_usage_mb", ctypes.c_float),
    ]


class RKLLMResult(ctypes.Structure):
    _fields_ = [
        ("text", ctypes.c_char_p),
        ("token_id", ctypes.c_int32),
        ("last_hidden_layer", RKLLMResultLastHiddenLayer),
        ("logits", RKLLMResultLogits),
        ("perf", RKLLMPerfStat),
    ]


LLMResultCallbackType = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(RKLLMResult), ctypes.c_void_p, ctypes.c_int)


class RKLLMCallback(ctypes.Structure):
    _fields_ = [
        ("result_callback", LLMResultCallbackType),
        ("result_userdata", ctypes.c_void_p),
        ("tokenizer_callback", ctypes.c_void_p),
        ("tokenizer_userdata", ctypes.c_void_p),
        ("embed_callback", ctypes.c_void_p),
        ("embed_userdata", ctypes.c_void_p),
    ]


def resolve_rkllm_lib(lib_path: str | Path | None = None, search_dir: Path | None = None) -> Path:
    """Locate `librkllmrt.so` v1.3.1 from explicit argument, `RKLLM_LIB_PATH`, or local/system paths."""
    candidates: list[Path] = []
    if lib_path:
        candidates.append(Path(lib_path))
    env_lib = os.environ.get("RKLLM_LIB_PATH")
    if env_lib:
        candidates.append(Path(env_lib))
    base = search_dir or Path(__file__).resolve().parent
    for rel in DEFAULT_LIB_CANDIDATES:
        p = Path(rel)
        candidates.append(p if p.is_absolute() else base / p)
        if not p.is_absolute():
            candidates.append(Path.cwd() / p)

    for c in candidates:
        if c.is_file():
            return c
    raise FileNotFoundError(
        "librkllmrt.so (v1.3.1) not found. Download it on your RK3588 board via:\n"
        "  curl -fL -o librkllmrt.so "
        "https://raw.githubusercontent.com/airockchip/rknn-llm/release-v1.3.1/"
        "rkllm-runtime/Linux/librkllm_api/aarch64/librkllmrt.so\n"
        "or set RKLLM_LIB_PATH=/path/to/librkllmrt.so."
    )


class RKLLMRuntime131:
    """Thin ctypes wrapper around Rockchip `librkllmrt.so` v1.3.1."""

    def __init__(self, lib_path: str | Path | None = None, *, search_dir: Path | None = None) -> None:
        resolved = resolve_rkllm_lib(lib_path, search_dir=search_dir)
        self.lib_path = resolved
        self.lib = ctypes.CDLL(str(resolved))
        self.lib.rkllm_createDefaultParam.restype = RKLLMParam
        self.lib.rkllm_init.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(RKLLMParam),
            ctypes.POINTER(RKLLMCallback),
        ]
        self.lib.rkllm_init.restype = ctypes.c_int
        self.lib.rkllm_run.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(RKLLMInput),
            ctypes.POINTER(RKLLMInferParam),
            ctypes.c_void_p,
        ]
        self.lib.rkllm_run.restype = ctypes.c_int
        self.lib.rkllm_destroy.argtypes = [ctypes.c_void_p]
        self.lib.rkllm_destroy.restype = ctypes.c_int
        self.lib.rkllm_set_chat_template.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_char_p,
        ]
        self.lib.rkllm_set_chat_template.restype = ctypes.c_int
        self.handle = ctypes.c_void_p(None)
        self._cb_ref = None
        self._cb_struct = None

    def create_default_param(self) -> RKLLMParam:
        return self.lib.rkllm_createDefaultParam()

    def init(self, param: RKLLMParam, callback_fn) -> None:
        self._cb_ref = LLMResultCallbackType(callback_fn)
        self._cb_struct = RKLLMCallback(result_callback=self._cb_ref)
        ret = self.lib.rkllm_init(ctypes.byref(self.handle), ctypes.byref(param), ctypes.byref(self._cb_struct))
        if ret != 0:
            raise RuntimeError(f"rkllm_init failed with status {ret}")

    def set_chat_template(self, system_prompt: str, prompt_prefix: str, prompt_postfix: str) -> None:
        ret = self.lib.rkllm_set_chat_template(
            self.handle,
            system_prompt.encode("utf-8"),
            prompt_prefix.encode("utf-8"),
            prompt_postfix.encode("utf-8"),
        )
        if ret != 0:
            raise RuntimeError(f"rkllm_set_chat_template failed with status {ret}")

    def run(self, rkllm_input: RKLLMInput, infer_param: RKLLMInferParam) -> None:
        ret = self.lib.rkllm_run(self.handle, ctypes.byref(rkllm_input), ctypes.byref(infer_param), None)
        if ret != 0:
            raise RuntimeError(f"rkllm_run failed with status {ret}")

    def destroy(self) -> None:
        if self.handle:
            self.lib.rkllm_destroy(self.handle)
            self.handle = ctypes.c_void_p(None)

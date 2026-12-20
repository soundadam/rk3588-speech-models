"""Extract Qwen3-ASR-1.7B text decoder into `Qwen3ForCausalLM` and quantize to RKLLM 1.3.1 (`W8A8_G128`).

Run on an x86-64 Linux machine (CUDA recommended for `W8A8_G128` calibration) with:
    pip install safetensors torch transformers rkllm_toolkit==1.3.1
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

COPY_SUPPORT_FILES = (
    "generation_config.json",
    "tokenizer_config.json",
    "tokenizer.json",
    "vocab.json",
    "merges.txt",
    "chat_template.json",
    "special_tokens_map.json",
    "preprocessor_config.json",
)


def map_thinker_key(src_key: str) -> str | None:
    """Map Qwen3-ASR `thinker.*` text decoder keys onto `Qwen3ForCausalLM` names."""
    if src_key.startswith("thinker.model."):
        return "model." + src_key[len("thinker.model.") :]
    if src_key == "thinker.lm_head.weight":
        return "lm_head.weight"
    return None


def extract_qwen3_text_hf(src_dir: Path, dst_dir: Path, *, dry_run: bool = False) -> Path:
    """Extract `Qwen3ForCausalLM` weights and rewrite config with standard 1D RoPE (`rope_scaling=None`)."""
    from safetensors import safe_open
    from safetensors.torch import save_file
    from transformers import Qwen3Config

    src_dir = src_dir.resolve()
    dst_dir = dst_dir.resolve()
    src_index = json.loads((src_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    src_config = json.loads((src_dir / "config.json").read_text(encoding="utf-8"))

    selected: dict[str, str] = {}
    shard_to_keys: dict[str, list[tuple[str, str]]] = {}
    for src_key, shard_name in src_index["weight_map"].items():
        dst_key = map_thinker_key(src_key)
        if dst_key is not None:
            selected[dst_key] = shard_name
            shard_to_keys.setdefault(shard_name, []).append((src_key, dst_key))

    print(f"Selected {len(selected)} text tensors across {len(shard_to_keys)} shard(s) from {src_dir}")
    if dry_run:
        return dst_dir

    dst_dir.mkdir(parents=True, exist_ok=True)
    total_size = 0
    for shard_name, pairs in sorted(shard_to_keys.items()):
        tensors = {}
        with safe_open(src_dir / shard_name, framework="pt", device="cpu") as f:
            for src_key, dst_key in pairs:
                t = f.get_tensor(src_key)
                tensors[dst_key] = t
                total_size += t.numel() * t.element_size()
        save_file(tensors, str(dst_dir / shard_name))
        print(f"  wrote {shard_name} ({len(tensors)} tensors)")

    dst_index = {"metadata": {"total_size": total_size}, "weight_map": selected}
    (dst_dir / "model.safetensors.index.json").write_text(
        json.dumps(dst_index, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    text_cfg = dict(src_config["thinker_config"]["text_config"])
    default_keys = set(Qwen3Config().to_dict().keys())
    filtered = {k: v for k, v in text_cfg.items() if k in default_keys}
    filtered["architectures"] = ["Qwen3ForCausalLM"]
    filtered["model_type"] = "qwen3"
    # Qwen3-ASR feeds identical 1D position IDs across all 3 MRoPE axes for speech + text tokens,
    # which collapses mathematically to standard 1D RoPE compatible with RKLLM's Qwen3 graph builder.
    filtered["rope_scaling"] = None

    gen_cfg = {}
    gen_path = src_dir / "generation_config.json"
    if gen_path.is_file():
        gen_cfg = json.loads(gen_path.read_text(encoding="utf-8"))
    filtered["pad_token_id"] = gen_cfg.get("pad_token_id", 151643)
    filtered["bos_token_id"] = gen_cfg.get("pad_token_id", 151643)
    filtered["eos_token_id"] = 151645

    Qwen3Config(**filtered).save_pretrained(dst_dir)
    for fname in COPY_SUPPORT_FILES:
        src_file = src_dir / fname
        if src_file.is_file():
            shutil.copy2(src_file, dst_dir / fname)
    return dst_dir


def build_rkllm(
    hf_text_dir: Path,
    out_rkllm: Path,
    *,
    dataset: Path,
    qdtype: str = "w8a8_g128",
    qalg: str = "normal",
    max_context: int = 1024,
    opt_level: int = 1,
    npu_cores: int = 3,
    target: str = "rk3588",
    device: str = "cuda",
) -> Path:
    from rkllm.api import RKLLM

    t0 = time.perf_counter()
    llm = RKLLM()
    if llm.load_huggingface(model=str(hf_text_dir), device=device, dtype="float16") != 0:
        raise RuntimeError(f"load_huggingface failed for {hf_text_dir}")

    build_kwargs: dict[str, object] = {
        "do_quantization": qdtype != "fp16",
        "optimization_level": opt_level,
        "target_platform": target,
        "num_npu_core": npu_cores,
        "max_context": max_context,
    }
    if qdtype != "fp16":
        build_kwargs["quantized_dtype"] = qdtype
        build_kwargs["quantized_algorithm"] = qalg
        build_kwargs["dataset"] = str(dataset)

    if llm.build(**build_kwargs) != 0:
        raise RuntimeError(f"llm.build failed for dtype={qdtype}")

    out_rkllm.parent.mkdir(parents=True, exist_ok=True)
    if llm.export_rkllm(str(out_rkllm)) != 0:
        raise RuntimeError(f"llm.export_rkllm failed: {out_rkllm}")

    mb = out_rkllm.stat().st_size / (1024 * 1024)
    print(f"Exported {out_rkllm}: {mb:.1f} MB in {time.perf_counter() - t0:.1f}s", flush=True)
    return out_rkllm


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-path", type=Path, help="Path to local Qwen/Qwen3-ASR-1.7B directory.")
    ap.add_argument(
        "--text-hf-dir",
        type=Path,
        default=Path("out/qwen3_text_hf"),
        help="Extracted Qwen3ForCausalLM HuggingFace directory.",
    )
    ap.add_argument(
        "--calib",
        type=Path,
        default=Path(__file__).resolve().parent / "calib_asr.json",
        help="Calibration prompt JSON for W8A8_G128 quantization.",
    )
    ap.add_argument(
        "--out-rkllm",
        type=Path,
        default=Path("out/qwen3_asr_1.7b_w8a8_g128_ctx1024_c3.rkllm"),
        help="Output .rkllm path.",
    )
    ap.add_argument("--dtype", default="w8a8_g128", choices=["w8a8_g128", "w8a8", "fp16"])
    ap.add_argument("--alg", default="normal")
    ap.add_argument("--max-context", type=int, default=1024)
    ap.add_argument("--opt-level", type=int, default=1)
    ap.add_argument("--cores", type=int, default=3)
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--target", default="rk3588")
    ap.add_argument("--extract-only", action="store_true")
    ap.add_argument("--quantize-only", action="store_true")
    args = ap.parse_args()

    if not args.quantize_only:
        if args.model_path is None:
            ap.error("--model-path is required unless --quantize-only is set")
        extract_qwen3_text_hf(args.model_path, args.text_hf_dir)

    if not args.extract_only:
        build_rkllm(
            args.text_hf_dir,
            args.out_rkllm,
            dataset=args.calib,
            qdtype=args.dtype,
            qalg=args.alg,
            max_context=args.max_context,
            opt_level=args.opt_level,
            npu_cores=args.cores,
            target=args.target,
            device=args.device,
        )


if __name__ == "__main__":
    main()

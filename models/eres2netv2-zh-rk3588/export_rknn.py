"""Export 3D-Speaker ERes2NetV2 ONNX to static 3s (`T=300`) & 5s (`T=500`) RK3588 FP16 RKNN buckets.

Run on an x86-64 Linux host with `onnx`, `numpy`, and `rknn-toolkit2`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import onnx

SIDECAR_FORMAT = "wmic-model-sidecar.v1"
SAMPLE_RATE = 16000
PRIMARY_SIDECAR_NAME = "3dspeaker_speech_eres2netv2_sv_zh-cn_16k-common.model.json"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def build_static_onnx(src_onnx: Path, dst_onnx: Path, frames: int) -> Path:
    model = onnx.load(str(src_onnx))
    in_dims = model.graph.input[0].type.tensor_type.shape.dim
    in_dims[0].dim_value = 1
    in_dims[1].dim_value = frames
    in_dims[2].dim_value = 80
    out_dims = model.graph.output[0].type.tensor_type.shape.dim
    out_dims[0].dim_value = 1
    out_dims[1].dim_value = 192
    dst_onnx.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(dst_onnx))
    return dst_onnx


def compile_rknn(
    onnx_path: Path,
    rknn_path: Path,
    *,
    target: str = "rk3588",
    opt_level: int = 3,
    compress_weight: bool = True,
) -> float:
    from rknn.api import RKNN

    t0 = time.perf_counter()
    rknn = RKNN(verbose=False)
    try:
        if (
            rknn.config(
                target_platform=target,
                optimization_level=opt_level,
                float_dtype="float16",
                compress_weight=compress_weight,
            )
            != 0
        ):
            raise RuntimeError("rknn.config failed")
        if rknn.load_onnx(str(onnx_path)) != 0:
            raise RuntimeError(f"rknn.load_onnx failed: {onnx_path}")
        if rknn.build(do_quantization=False) != 0:
            raise RuntimeError("rknn.build failed")
        rknn_path.parent.mkdir(parents=True, exist_ok=True)
        if rknn.export_rknn(str(rknn_path)) != 0:
            raise RuntimeError(f"rknn.export_rknn failed: {rknn_path}")
    finally:
        rknn.release()
    return time.perf_counter() - t0


def write_sidecar(path: Path, *, model_id: str, rknn_name: str, frames: int) -> None:
    doc: dict[str, Any] = {
        "format": SIDECAR_FORMAT,
        "model_id": model_id,
        "files": {"rknn": rknn_name},
        "inputs": [{"name": "x", "shape": [1, frames, 80], "dtype": "float32"}],
        "outputs": [{"name": "embedding", "shape": [1, 192], "dtype": "float32"}],
        "frames": frames,
        "sample_rate": SAMPLE_RATE,
        "params": {"family": "eres2netv2"},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--src",
        type=Path,
        required=True,
        help="Path to 3dspeaker_speech_eres2netv2_sv_zh-cn_16k-common.onnx.",
    )
    ap.add_argument("--out-dir", type=Path, default=Path("out"), help="Output directory.")
    ap.add_argument("--frames", type=int, nargs="+", default=[300, 500], help="Static Fbank frame buckets.")
    ap.add_argument("--target", default="rk3588")
    ap.add_argument("--onnx-only", action="store_true")
    args = ap.parse_args()

    for idx, frames in enumerate(sorted(args.frames)):
        secs = frames // 100
        tag = f"{secs}s"
        onnx_out = args.out_dir / f"eres2netv2_{tag}.onnx"
        rknn_name = f"eres2netv2_{tag}_fp16.rknn"
        rknn_out = args.out_dir / rknn_name
        build_static_onnx(args.src, onnx_out, frames)
        if not args.onnx_only:
            dt = compile_rknn(onnx_out, rknn_out, target=args.target)
            side_name = PRIMARY_SIDECAR_NAME if idx == 0 else f"eres2netv2-{tag}.model.json"
            side_out = args.out_dir / side_name
            write_sidecar(side_out, model_id=f"eres2netv2-{tag}", rknn_name=rknn_name, frames=frames)
            print(
                f"Exported {rknn_name} ({rknn_out.stat().st_size / (1024 * 1024):.1f} MB, "
                f"{dt:.1f}s, sha256={_sha256(rknn_out)})"
            )


if __name__ == "__main__":
    main()

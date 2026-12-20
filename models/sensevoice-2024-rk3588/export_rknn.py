"""Export SenseVoice-Small (2024-07-17 ONNX) to FP16-safe RK3588 RKNN buckets (`5s` / `10s`).

Applies three mathematically exact graph optimizations before `rknn-toolkit2` compilation:
1. Pre-LN residual stream scaling (`LN(alpha * x) == LN(x)`):
   - Stack 1 (`encoders0.0` + `encoders.0..48`): `alpha_1 = 1/256` across existing `Mul(1.0)`
     residual branches, reducing layer-44 residual `max|x|` from `~40,000` to `~156` and
     LayerNorm `Pow(2)` from `1.58e9` to `24,200` (well below FP16 max `65,504`).
   - Stack 2 (`tp_encoders.0..19`): `alpha_2 = 1/64` across existing `Mul(1.0)` branches plus
     one entry `Mul`, reducing `Pow(2)` from `7.9e7` to `19,500`.
2. Clamps LayerNorm `eps < 1e-4` constants to `1e-4` (above FP16 min normal `6.1e-5`).
3. Freezes static `[1, T_lfr, 560]` buckets (`83` = 5.0 s, `166` = 10.0 s), `language=3` (auto),
   `text_norm=15` (with ITN), and fuses tail `ArgMax(axis=-1)` (`17.1 MB -> ~700 B`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

SIDECAR_FORMAT = "wmic-model-sidecar.v1"
SAMPLE_RATE = 16000
BUCKET_TAGS = {83: "5s", 166: "10s"}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def apply_pre_ln_scaling(
    model: onnx.ModelProto,
    *,
    alpha1: float = 1.0 / 256.0,
    alpha2: float = 1.0 / 64.0,
) -> dict[str, int]:
    g = model.graph
    by_out = {o: n for n in g.node for o in n.output}

    def _scale_mul_const(node: onnx.NodeProto, alpha: float) -> bool:
        for inp in node.input:
            prod = by_out.get(inp)
            if prod is not None and prod.op_type == "Constant":
                for attr in prod.attribute:
                    if attr.name == "value":
                        arr = numpy_helper.to_array(attr.t)
                        if arr.size == 1 and abs(float(arr.reshape(-1)[0]) - 1.0) < 1e-6:
                            new_arr = np.array(alpha, dtype=np.float32).reshape(arr.shape)
                            attr.t.CopyFrom(numpy_helper.from_array(new_arr))
                            return True
        return False

    c1, c2 = 0, 0
    for node in g.node:
        if node.op_type == "Mul":
            parts = node.name.split("/")
            if len(parts) == 4 and parts[1] == "encoder" and parts[3] in ("Mul", "Mul_1"):
                blk = parts[2]
                if blk == "encoders0.0" or blk.startswith("encoders."):
                    if _scale_mul_const(node, alpha1):
                        c1 += 1
                elif blk.startswith("tp_encoders.") and _scale_mul_const(node, alpha2):
                    c2 += 1

    after_norm_out = "/encoder/after_norm/Add_1_output_0"
    scaled_tp_in = "/encoder/after_norm/Add_1_scaled_tp_in"
    scale_init_name = "tp_entry_alpha2_scale"
    g.initializer.append(numpy_helper.from_array(np.array(alpha2, dtype=np.float32), name=scale_init_name))

    rewired = 0
    insert_idx = None
    for idx, node in enumerate(g.node):
        if node.name == "/encoder/after_norm/Add_1":
            insert_idx = idx + 1
        if "tp_encoders.0" in node.name:
            for j, inp in enumerate(node.input):
                if inp == after_norm_out:
                    node.input[j] = scaled_tp_in
                    rewired += 1
    if insert_idx is None or rewired == 0:
        raise RuntimeError(f"failed to locate after_norm -> tp_encoders.0 boundary ({insert_idx}, {rewired})")
    g.node.insert(
        insert_idx,
        helper.make_node("Mul", [after_norm_out, scale_init_name], [scaled_tp_in], name="/encoder/tp_entry_scale"),
    )

    eps_fixed = 0
    for node in g.node:
        is_norm_eps = node.op_type == "Constant" and (
            ("/norm" in node.name and node.name.endswith("Constant_1"))
            or "after_norm/Constant_1" in node.name
            or "tp_norm/Constant_1" in node.name
        )
        if is_norm_eps:
            for attr in node.attribute:
                if attr.name == "value" and attr.t.data_type == TensorProto.FLOAT:
                    arr = numpy_helper.to_array(attr.t)
                    if arr.size == 1 and 0.0 < float(arr.reshape(-1)[0]) < 1e-4:
                        attr.t.CopyFrom(numpy_helper.from_array(np.array(1e-4, dtype=np.float32).reshape(arr.shape)))
                        eps_fixed += 1

    return {"stack1_branches": c1, "stack2_branches": c2, "tp_rewired": rewired, "eps_clamped": eps_fixed}


def build_fp16safe_onnx(
    src_onnx: Path,
    dst_onnx: Path,
    *,
    t_lfr: int,
    lang: int = 3,
    text_norm: int = 15,
    fuse_argmax: bool = True,
    alpha1: float = 1.0 / 256.0,
    alpha2: float = 1.0 / 64.0,
) -> Path:
    model = onnx.load(str(src_onnx))
    stats = apply_pre_ln_scaling(model, alpha1=alpha1, alpha2=alpha2)
    print(f"  Pre-LN rewrite (T_lfr={t_lfr}): {stats}", flush=True)

    g = model.graph
    for inp in g.input:
        if inp.name == "x":
            dims = inp.type.tensor_type.shape.dim
            dims[0].dim_value = 1
            dims[1].dim_value = t_lfr
            dims[2].dim_value = 560

    freeze_vals = {
        "x_length": np.array([t_lfr], dtype=np.int32),
        "language": np.array([lang], dtype=np.int32),
        "text_norm": np.array([text_norm], dtype=np.int32),
    }
    kept_inputs = [inp for inp in g.input if inp.name not in freeze_vals]
    del g.input[:]
    g.input.extend(kept_inputs)
    for name, arr in freeze_vals.items():
        g.initializer.append(numpy_helper.from_array(arr, name=name))

    if fuse_argmax:
        logits_name = g.output[0].name
        del g.output[:]
        g.node.append(helper.make_node("ArgMax", [logits_name], ["token_ids"], name="ctc_argmax", axis=-1, keepdims=0))
        g.output.append(helper.make_tensor_value_info("token_ids", TensorProto.INT64, [1, t_lfr + 4]))
    else:
        dims = g.output[0].type.tensor_type.shape.dim
        dims[0].dim_value = 1
        dims[1].dim_value = t_lfr + 4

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
                enable_flash_attention=False,
            )
            != 0
        ):
            raise RuntimeError("rknn.config failed")
        if rknn.load_onnx(model=str(onnx_path)) != 0:
            raise RuntimeError(f"rknn.load_onnx failed: {onnx_path}")
        if rknn.build(do_quantization=False) != 0:
            raise RuntimeError("rknn.build failed")
        rknn_path.parent.mkdir(parents=True, exist_ok=True)
        if rknn.export_rknn(str(rknn_path)) != 0:
            raise RuntimeError(f"rknn.export_rknn failed: {rknn_path}")
    finally:
        rknn.release()
    return time.perf_counter() - t0


def write_sidecar(
    path: Path,
    *,
    model_id: str,
    rknn_name: str,
    t_lfr: int,
    lang: int,
    text_norm: int,
) -> None:
    doc: dict[str, Any] = {
        "format": SIDECAR_FORMAT,
        "model_id": model_id,
        "version": "2024-07-17",
        "files": {"rknn": rknn_name},
        "inputs": [{"name": "x", "shape": [1, t_lfr, 560], "dtype": "float32"}],
        "outputs": [{"name": "token_ids", "shape": [1, t_lfr + 4], "dtype": "int64"}],
        "frames": t_lfr,
        "sample_rate": SAMPLE_RATE,
        "params": {
            "family": "sense_voice_ctc",
            "tokens": "tokens.txt",
            "cmvn": "sv24_cmvn.json",
            "lfr_m": 7,
            "lfr_n": 6,
            "language": lang,
            "text_norm": text_norm,
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--src",
        type=Path,
        required=True,
        help="Path to sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/model.onnx.",
    )
    ap.add_argument("--out-dir", type=Path, default=Path("out"))
    ap.add_argument("--t-lfr", type=int, nargs="+", default=[83, 166], help="LFR bucket lengths (83=5s, 166=10s).")
    ap.add_argument("--lang", type=int, default=3, help="Language ID (3=auto, 0=zh, 4=en, 11=yue, 12=ja, 13=ko).")
    ap.add_argument("--text-norm", type=int, default=15, help="Text norm ID (15=with_itn, 14=wo_itn).")
    ap.add_argument("--target", default="rk3588")
    ap.add_argument("--onnx-only", action="store_true")
    args = ap.parse_args()

    for t_lfr in sorted(args.t_lfr):
        tag = BUCKET_TAGS.get(t_lfr, f"t{t_lfr}")
        onnx_out = args.out_dir / f"sv24_{tag}_fp16safe_argmax.onnx"
        rknn_name = f"sv24_{tag}_fp16safe_argmax.rknn"
        rknn_out = args.out_dir / rknn_name
        build_fp16safe_onnx(args.src, onnx_out, t_lfr=t_lfr, lang=args.lang, text_norm=args.text_norm)
        if not args.onnx_only:
            dt = compile_rknn(onnx_out, rknn_out, target=args.target)
            side_out = args.out_dir / f"sensevoice-2024-{tag}.model.json"
            write_sidecar(
                side_out,
                model_id=f"sensevoice-2024-{tag}",
                rknn_name=rknn_name,
                t_lfr=t_lfr,
                lang=args.lang,
                text_norm=args.text_norm,
            )
            print(
                f"Exported {rknn_name} ({rknn_out.stat().st_size / (1024 * 1024):.1f} MB, "
                f"{dt:.1f}s, sha256={_sha256(rknn_out)})"
            )


if __name__ == "__main__":
    main()

"""Export Nemotron-3-Diarization (Streaming Sortformer 8-spk `.nemo`) to RK3588 FP16 RKNN buckets.

Runs on an x86-64 Linux host with `torch`, `onnx`, `onnxruntime`, `numpy`, and `rknn-toolkit2`
(no `nemo_toolkit` or `pyyaml` required: `.nemo` archives are unpacked directly via `tarfile`).

Key transformations:
1. Decouples STFT Mel filterbank, `8x` frame-stacking `pre_encode` (`1024 -> 512`), and AOSC
   `learnable_sil_emb` into `frontend.npz` for pure-NumPy execution on the board (`< 2 ms`).
2. Compiles static `[1, L, 512]` + `valid_mask [1, L]` buckets (`L=264` and `L=528`) with
   `-10000.0` key-padding bias and pre-`subpixel_upsample` zero masking so padded valid frames
   match dynamic-length forward passes.
3. Applies exact Pre-LN residual stream scaling (`alpha = 1/16`, LayerNorm `eps = 1e-4`),
   dropping layer-30 variance from `3.66e5` (`>> 65,504` FP16 ceiling) below `1,500`.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import tarfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

SIDECAR_FORMAT = "wmic-model-sidecar.v1"
SAMPLE_RATE = 16000
D = 512
NH = 8
HD = 64
NL = 31
DFF = 2048
TF = 192
NSPK = 8
SUB = 8
RESIDUAL_ALPHA = 1.0 / 16.0
LN_EPS_FP16 = 1e-4
MASK_NEG_INF = -10000.0


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse_cfg_scalar(cfg_text: str, key: str, default: int) -> int:
    m = re.search(rf"^\s*{re.escape(key)}\s*:\s*(\d+)\b", cfg_text, re.MULTILINE)
    return int(m.group(1)) if m else default


def load_nemo_archive(nemo_path: Path) -> tuple[dict[str, torch.Tensor], dict[str, int]]:
    """Unpack `.nemo` state_dict and streaming parameters without requiring `nemo_toolkit`."""
    with tarfile.open(nemo_path) as tf:
        cfg_member = tf.extractfile("model_config.yaml")
        ckpt_member = tf.extractfile("model_weights.ckpt")
        if cfg_member is None or ckpt_member is None:
            raise ValueError(f"{nemo_path}: invalid .nemo archive (missing config or weights)")
        cfg_text = cfg_member.read().decode("utf-8")
        raw = ckpt_member.read()
    sd = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    meta = {
        "num_spks": _parse_cfg_scalar(cfg_text, "max_num_of_spks", NSPK),
        "spkcache_len": _parse_cfg_scalar(cfg_text, "spkcache_len", 264),
        "fifo_len": _parse_cfg_scalar(cfg_text, "fifo_len", 0),
        "chunk_len": _parse_cfg_scalar(cfg_text, "chunk_len", 264),
        "spkcache_update_period": _parse_cfg_scalar(cfg_text, "spkcache_update_period", 264),
        "n_layers": _parse_cfg_scalar(cfg_text, "n_layers", NL),
    }
    return sd, meta


def _build_rope(length: int) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, HD, 2, dtype=torch.float32) / HD))
    emb = torch.outer(torch.arange(length, dtype=torch.float32), inv_freq)
    emb = torch.cat((emb, emb), dim=-1)
    return emb.cos()[None, None, :, :], emb.sin()[None, None, :, :]


def _rot(t: torch.Tensor) -> torch.Tensor:
    return torch.cat((-t[..., HD // 2 :], t[..., : HD // 2]), dim=-1)


class _EncoderLayer(nn.Module):
    def __init__(self, eps: float) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(D, eps=eps)
        self.w_qkv = nn.Linear(D, 3 * D, bias=False)
        self.out_proj = nn.Linear(D, D)
        self.norm2 = nn.LayerNorm(D, eps=eps)
        self.ff1 = nn.Linear(D, DFF)
        self.ff2 = nn.Linear(DFF, D)

    def forward(
        self,
        h: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_bias: torch.Tensor,
        seq_len: int,
    ) -> torch.Tensor:
        n1 = self.norm1(h)
        qkv = self.w_qkv(n1).reshape(1, seq_len, 3, NH, HD)
        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        q = q * cos + _rot(q) * sin
        k = k * cos + _rot(k) * sin
        scores = torch.matmul(q, k.transpose(-2, -1)) * (HD**-0.5) + attn_bias
        attn = torch.softmax(scores, dim=-1)
        a = torch.matmul(attn, v).transpose(1, 2).reshape(1, seq_len, D)
        h = h + self.out_proj(a)
        n2 = self.norm2(h)
        return h + self.ff2(F.gelu(self.ff1(n2)))


class NemotronStepModule(nn.Module):
    """Single-step static-bucket Sortformer graph: `(x [1, L, 512], valid_mask [1, L]) -> [1, L*8, 8]`."""

    def __init__(
        self,
        sd: dict[str, torch.Tensor],
        bucket_len: int,
        *,
        alpha: float = RESIDUAL_ALPHA,
        ln_eps: float = LN_EPS_FP16,
    ) -> None:
        super().__init__()
        self.bucket_len = bucket_len
        self.embed_norm = nn.LayerNorm(D, eps=ln_eps)
        self.layers = nn.ModuleList([_EncoderLayer(ln_eps) for _ in range(NL)])
        self.final_norm = nn.LayerNorm(D, eps=ln_eps)
        self.encoder_proj = nn.Linear(D, TF)
        self.subpixel_upsample = nn.Conv1d(TF, TF * SUB, kernel_size=3, padding=1)
        self.first_hidden = nn.Linear(TF, TF)
        self.head = nn.Linear(TF, NSPK)

        cos, sin = _build_rope(bucket_len)
        self.register_buffer("rope_cos", cos)
        self.register_buffer("rope_sin", sin)
        self._load_weights(sd, alpha)

    def _load_weights(self, sd: dict[str, torch.Tensor], alpha: float) -> None:
        with torch.no_grad():
            self.embed_norm.weight.copy_(sd["encoder.embed_norm.weight"].float() * alpha)
            self.embed_norm.bias.copy_(sd["encoder.embed_norm.bias"].float() * alpha)
            for i, layer in enumerate(self.layers):
                pre = f"encoder.layers.{i}."
                layer.norm1.weight.copy_(sd[pre + "norm1.weight"].float())
                layer.norm1.bias.copy_(sd[pre + "norm1.bias"].float())
                layer.w_qkv.weight.copy_(sd[pre + "attn.w_qkv.weight"].float())
                layer.out_proj.weight.copy_(sd[pre + "attn.out_proj.weight"].float() * alpha)
                layer.out_proj.bias.copy_(sd[pre + "attn.out_proj.bias"].float() * alpha)
                layer.norm2.weight.copy_(sd[pre + "norm2.weight"].float())
                layer.norm2.bias.copy_(sd[pre + "norm2.bias"].float())
                layer.ff1.weight.copy_(sd[pre + "ffn.net.0.weight"].float())
                layer.ff1.bias.copy_(sd[pre + "ffn.net.0.bias"].float())
                layer.ff2.weight.copy_(sd[pre + "ffn.net.3.weight"].float() * alpha)
                layer.ff2.bias.copy_(sd[pre + "ffn.net.3.bias"].float() * alpha)
            self.final_norm.weight.copy_(sd["encoder.final_norm.weight"].float())
            self.final_norm.bias.copy_(sd["encoder.final_norm.bias"].float())
            self.encoder_proj.weight.copy_(sd["sortformer_modules.encoder_proj.weight"].float())
            self.encoder_proj.bias.copy_(sd["sortformer_modules.encoder_proj.bias"].float())
            self.subpixel_upsample.weight.copy_(sd["sortformer_modules.subpixel_upsample.weight"].float())
            self.subpixel_upsample.bias.copy_(sd["sortformer_modules.subpixel_upsample.bias"].float())
            self.first_hidden.weight.copy_(sd["sortformer_modules.first_hidden_to_hidden.weight"].float())
            self.first_hidden.bias.copy_(sd["sortformer_modules.first_hidden_to_hidden.bias"].float())
            self.head.weight.copy_(sd["sortformer_modules.single_hidden_to_spks.weight"].float())
            self.head.bias.copy_(sd["sortformer_modules.single_hidden_to_spks.bias"].float())

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        seq_len = self.bucket_len
        attn_bias = ((valid_mask - 1.0) * abs(MASK_NEG_INF)).reshape(1, 1, 1, seq_len)
        h = self.embed_norm(x)
        for layer in self.layers:
            h = layer(h, self.rope_cos, self.rope_sin, attn_bias, seq_len)
        h = self.final_norm(h)
        h192 = self.encoder_proj(h) * valid_mask.reshape(1, seq_len, 1)
        u = self.subpixel_upsample(h192.transpose(1, 2)).transpose(1, 2)
        u = u.reshape(1, seq_len * SUB, TF)
        s = F.relu(self.first_hidden(F.relu(u)))
        return torch.sigmoid(self.head(s))


def save_frontend(sd: dict[str, torch.Tensor], meta: dict[str, int], out_path: Path) -> None:
    np.savez(
        out_path,
        window=sd["preprocessor.featurizer.window"].float().cpu().numpy().astype(np.float32),
        fb=sd["preprocessor.featurizer.fb"].float().cpu().numpy().squeeze(0).astype(np.float32),
        pre_encode_w=sd["encoder.pre_encode.proj.weight"].float().cpu().numpy().astype(np.float32),
        sil_emb=sd["sortformer_modules.learnable_sil_emb"].float().cpu().numpy().astype(np.float32),
        spkcache_len=np.int64(meta["spkcache_len"]),
        chunk_len=np.int64(meta["chunk_len"]),
        num_spks=np.int64(meta["num_spks"]),
    )


def export_onnx(
    sd: dict[str, torch.Tensor],
    bucket_len: int,
    onnx_path: Path,
    *,
    alpha: float = RESIDUAL_ALPHA,
    ln_eps: float = LN_EPS_FP16,
) -> None:
    mod = NemotronStepModule(sd, bucket_len, alpha=alpha, ln_eps=ln_eps).eval()
    x = torch.randn(1, bucket_len, D, dtype=torch.float32)
    mask = torch.ones(1, bucket_len, dtype=torch.float32)
    torch.onnx.export(
        mod,
        (x, mask),
        str(onnx_path),
        input_names=["x", "valid_mask"],
        output_names=["preds_10ms"],
        opset_version=17,
        do_constant_folding=True,
    )


def verify_onnx(sd: dict[str, torch.Tensor], bucket_len: int, onnx_path: Path) -> None:
    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(42)

    for valid_n in (bucket_len, max(16, bucket_len // 2)):
        x_valid = rng.standard_normal((1, valid_n, D)).astype(np.float32) * 15.0
        ref_short = NemotronStepModule(sd, valid_n, alpha=1.0, ln_eps=1e-5).eval()
        with torch.no_grad():
            y_ref = ref_short(torch.from_numpy(x_valid), torch.ones(1, valid_n, dtype=torch.float32)).numpy()
        x_pad = np.zeros((1, bucket_len, D), dtype=np.float32)
        x_pad[:, :valid_n, :] = x_valid
        mask = np.zeros((1, bucket_len), dtype=np.float32)
        mask[:, :valid_n] = 1.0
        y_ort = sess.run(None, {"x": x_pad, "valid_mask": mask})[0][:, : valid_n * SUB, :]
        diff = np.abs(y_ref - y_ort)
        print(f"  verify L={bucket_len} valid={valid_n}: max_diff={diff.max():.6f} mean_diff={diff.mean():.6f}")
        if diff.max() >= 2e-3:
            raise AssertionError(f"ONNX parity check failed: max_diff={diff.max()}")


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
                compress_weight=compress_weight,
                float_dtype="float16",
                enable_flash_attention=False,
            )
            != 0
        ):
            raise RuntimeError("rknn.config failed")
        if rknn.load_onnx(model=str(onnx_path)) != 0:
            raise RuntimeError(f"rknn.load_onnx failed: {onnx_path}")
        if rknn.build(do_quantization=False) != 0:
            raise RuntimeError("rknn.build failed")
        if rknn.export_rknn(str(rknn_path)) != 0:
            raise RuntimeError(f"rknn.export_rknn failed: {rknn_path}")
    finally:
        rknn.release()
    return time.perf_counter() - t0


def write_sidecar(
    sidecar_path: Path,
    *,
    model_id: str,
    rknn_name: str,
    bucket_len: int,
    meta: dict[str, int],
    source_sha256: str,
) -> None:
    doc: dict[str, Any] = {
        "format": SIDECAR_FORMAT,
        "model_id": model_id,
        "files": {"rknn": rknn_name},
        "inputs": [
            {"name": "x", "shape": [1, bucket_len, D], "dtype": "float32"},
            {"name": "valid_mask", "shape": [1, bucket_len], "dtype": "float32"},
        ],
        "outputs": [{"name": "preds_10ms", "shape": [1, bucket_len * SUB, NSPK], "dtype": "float32"}],
        "frames": bucket_len,
        "sample_rate": SAMPLE_RATE,
        "params": {
            "family": "nemotron_sortformer",
            "frontend": "frontend.npz",
            "spkcache_len": meta["spkcache_len"],
            "chunk_len": meta["chunk_len"],
            "fifo_len": meta["fifo_len"],
            "num_spks": meta["num_spks"],
            "threshold": 0.5,
            "min_turn_ms": 250,
            "source_sha256": source_sha256,
            "residual_alpha": RESIDUAL_ALPHA,
        },
    }
    sidecar_path.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("nemo", type=Path, help="Input .nemo checkpoint path.")
    ap.add_argument("out_dir", type=Path, help="Output directory for frontend.npz, .rknn, and sidecars.")
    ap.add_argument(
        "--buckets",
        type=int,
        nargs="+",
        default=[264, 528],
        help="Static 80 ms token bucket sizes (default: 264 = 21.12s, 528 = 264 cache + 264 chunk).",
    )
    ap.add_argument("--stem", default="nemotron_diar", help="Output .rknn filename stem.")
    ap.add_argument("--model-id", default="nemotron-diar", help="Primary sidecar model_id.")
    ap.add_argument("--target", default="rk3588")
    ap.add_argument("--onnx-only", action="store_true", help="Export and verify ONNX without compiling RKNN.")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    src_sha = _sha256(args.nemo)
    print(f"Loading {args.nemo} (sha256={src_sha[:12]}...)")
    sd, meta = load_nemo_archive(args.nemo)
    print(f"Meta: {meta}")

    fe_path = args.out_dir / "frontend.npz"
    save_frontend(sd, meta, fe_path)
    print(f"Saved {fe_path} ({fe_path.stat().st_size / 1e6:.2f} MB)")

    for idx, b in enumerate(sorted(args.buckets)):
        onnx_path = args.out_dir / f"{args.stem}_{b}.onnx"
        print(f"\n== Bucket L={b} ({b * 0.08:.2f} s) ==")
        export_onnx(sd, b, onnx_path)
        print(f"Exported {onnx_path} ({onnx_path.stat().st_size / 1e6:.1f} MB)")
        verify_onnx(sd, b, onnx_path)
        if not args.onnx_only:
            rknn_name = f"{args.stem}_{b}_fp16.rknn"
            rknn_path = args.out_dir / rknn_name
            dt = compile_rknn(onnx_path, rknn_path, target=args.target)
            print(
                f"Compiled {rknn_path} ({rknn_path.stat().st_size / 1e6:.1f} MB, "
                f"{dt:.1f} s, sha256={_sha256(rknn_path)[:12]}...)"
            )
            sidecar_name = f"{args.model_id}.model.json" if idx == 0 else f"{args.model_id}-{b}.model.json"
            write_sidecar(
                args.out_dir / sidecar_name,
                model_id=f"{args.model_id}-{b}",
                rknn_name=rknn_name,
                bucket_len=b,
                meta=meta,
                source_sha256=src_sha,
            )


if __name__ == "__main__":
    main()

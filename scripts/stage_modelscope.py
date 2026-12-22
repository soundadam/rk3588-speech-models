"""Local staging, SHA-256 verification, and optional ModelScope uploader for RK3588 speech models.

Safety default:
    This script NEVER contacts remote servers or uploads weights unless `--upload` is explicitly
    passed on the command line. Without `--upload`, it validates tracked files and stages local
    ModelScope directories with byte-size and SHA-256 verification.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
MODELS_ROOT = REPO_ROOT / "models"
VISIBILITY_MAP = {"private": 1, "public": 5}
UPLOAD_IGNORE_PATTERNS = ["__pycache__/**", "*.pyc", ".DS_Store"]


@dataclass(frozen=True)
class BinaryAsset:
    dest_name: str
    size_bytes: int
    sha256: str
    rel_candidates: tuple[str, ...]


@dataclass(frozen=True)
class ModelSpec:
    slug: str
    required_repo_files: tuple[str, ...]
    binary_assets: tuple[BinaryAsset, ...]


MODEL_SPECS: dict[str, ModelSpec] = {
    "firered-asr2-ctc-rk3588": ModelSpec(
        slug="firered-asr2-ctc-rk3588",
        required_repo_files=(
            "README.md",
            "configuration.json",
            "LICENSE",
            "NOTICE",
            "cmvn.json",
            "export_rknn.py",
            "infer_rknn.py",
            "sidecars/sherpa-onnx-fire-red-asr2-ctc-zh_en-int8-2026-02-25.model.json",
            "sidecars/firered-asr2-ctc-10s.model.json",
        ),
        binary_assets=(
            BinaryAsset(
                dest_name="firered_v3_5s_allfuse.rknn",
                size_bytes=1433474540,
                sha256="2474cd493af3b5a73031a1c087edbac64519c659b502c9ff27c4e74a98bd0f66",
                rel_candidates=(
                    "firered_v3_5s_allfuse.rknn",
                    "asr/out_v3/firered_v3_5s_allfuse.rknn",
                ),
            ),
            BinaryAsset(
                dest_name="firered_v3_10s_allfuse.rknn",
                size_bytes=1458719853,
                sha256="2f5e5a7c634af904e216abf5533e62da8884d82c1b13676ce3d5e8dc069d2231",
                rel_candidates=(
                    "firered_v3_10s_allfuse.rknn",
                    "asr/out_v3/firered_v3_10s_allfuse.rknn",
                ),
            ),
            BinaryAsset(
                dest_name="tokens.txt",
                size_bytes=79172,
                sha256="1bc613de2112d257e61a349c3e72d1b1a9cf19c33d3ca954197ad2171e5ea07b",
                rel_candidates=(
                    "firered-asr2-ctc-rk3588/tokens.txt",
                    "asr/sherpa-onnx-fire-red-asr2-ctc-zh_en-int8-2026-02-25/tokens.txt",
                    "tokens.txt",
                ),
            ),
        ),
    ),
    "qwen3-asr-1.7b-rk3588": ModelSpec(
        slug="qwen3-asr-1.7b-rk3588",
        required_repo_files=(
            "README.md",
            "configuration.json",
            "LICENSE",
            "NOTICE",
            "calib_asr.json",
            "chat_template.json",
            "preprocessor_config.json",
            "rkllm_binding.py",
            "export_audio_rknn.py",
            "export_llm_rkllm.py",
            "infer_rk3588.py",
        ),
        binary_assets=(
            BinaryAsset(
                dest_name="qwen3_audio_8s_fp16.rknn",
                size_bytes=647121388,
                sha256="e719b9a037f48765e182e66d65ddc49ee5edc86a318038422222168cca7869f0",
                rel_candidates=(
                    "qwen3_audio_8s_fp16.rknn",
                    "qwen3-asr/out/qwen3_audio_8s_fp16.rknn",
                ),
            ),
            BinaryAsset(
                dest_name="qwen3_asr_1.7b_w8a8_g128_ctx1024_c3.rkllm",
                size_bytes=2555883308,
                sha256="4a555204bae9ab63846fe75509dd0461003281ea276ec09824748eac8af23f09",
                rel_candidates=(
                    "qwen3_asr_1.7b_w8a8_g128_ctx1024_c3.rkllm",
                    "qwen3_asr_1.7b_w8a8_g128_normal_ctx1024_c3.rkllm",
                    "qwen3-asr/out/qwen3_asr_1.7b_w8a8_g128_normal_ctx1024_c3.rkllm",
                    "qwen3-asr/out/qwen3_asr_1.7b_w8a8_g128_ctx1024_c3.rkllm",
                ),
            ),
        ),
    ),
    "eres2netv2-zh-rk3588": ModelSpec(
        slug="eres2netv2-zh-rk3588",
        required_repo_files=(
            "README.md",
            "configuration.json",
            "LICENSE",
            "NOTICE",
            "export_rknn.py",
            "infer_rknn.py",
            "sidecars/3dspeaker_speech_eres2netv2_sv_zh-cn_16k-common.model.json",
            "sidecars/eres2netv2-5s.model.json",
        ),
        binary_assets=(
            BinaryAsset(
                dest_name="eres2netv2_3s_fp16.rknn",
                size_bytes=38974956,
                sha256="a6eebe568813473f50cf9615defd35ff3b4a628e432856ffcddda428e1717f11",
                rel_candidates=(
                    "eres2netv2_3s_fp16.rknn",
                    "spk/eres2netv2_3s_fp16.rknn",
                ),
            ),
            BinaryAsset(
                dest_name="eres2netv2_5s_fp16.rknn",
                size_bytes=39865644,
                sha256="61eab4695c492e160aca779cbdd5bd7de3b46bcc99f315884569ec02057fe15b",
                rel_candidates=(
                    "eres2netv2_5s_fp16.rknn",
                    "spk/eres2netv2_5s_fp16.rknn",
                ),
            ),
        ),
    ),
    "sensevoice-2024-rk3588": ModelSpec(
        slug="sensevoice-2024-rk3588",
        required_repo_files=(
            "README.md",
            "configuration.json",
            "MODEL_LICENSE",
            "LICENSE-CODE",
            "NOTICE",
            "sv24_cmvn.json",
            "export_rknn.py",
            "infer_rknn.py",
            "sidecars/sensevoice-2024-5s.model.json",
            "sidecars/sensevoice-2024-10s.model.json",
        ),
        binary_assets=(
            BinaryAsset(
                dest_name="sv24_5s_fp16safe_argmax.rknn",
                size_bytes=484212331,
                sha256="48c42334713ce0459396c51463415d82f9fbc1c88393be887b7fe21c5a91d7ff",
                rel_candidates=(
                    "sv24_5s_fp16safe_argmax.rknn",
                    "asr/out/sv24_5s_fp16safe_argmax.rknn",
                ),
            ),
            BinaryAsset(
                dest_name="sv24_10s_fp16safe_argmax.rknn",
                size_bytes=488646445,
                sha256="13af6f4f706d18b95daa1496c2b986594feb554be74cf41a6ec82bf28e0e5c43",
                rel_candidates=(
                    "sv24_10s_fp16safe_argmax.rknn",
                    "asr/out/sv24_10s_fp16safe_argmax.rknn",
                ),
            ),
            BinaryAsset(
                dest_name="tokens.txt",
                size_bytes=315894,
                sha256="f449eb28dc567533d7fa59be34e2abca8784f771850c78a47fb731a31429a1dc",
                rel_candidates=(
                    "sensevoice-2024-rk3588/tokens.txt",
                    "asr/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/tokens.txt",
                    "tokens.txt",
                ),
            ),
        ),
    ),
    "nemotron-diar-streaming-rk3588": ModelSpec(
        slug="nemotron-diar-streaming-rk3588",
        required_repo_files=(
            "README.md",
            "configuration.json",
            "NVIDIA-OPEN-MODEL-LICENSE.txt",
            "LICENSE-CODE",
            "NOTICE",
            "export_rknn.py",
            "infer_rknn.py",
            "sidecars/nemotron-diar.model.json",
            "sidecars/nemotron-diar-528.model.json",
        ),
        binary_assets=(
            BinaryAsset(
                dest_name="frontend.npz",
                size_bytes=2234166,
                sha256="77a2c0cde4a8d6046498dbca3e83d8e75aca100f2b7b61800dff83ddf300f80b",
                rel_candidates=(
                    "nemotron/out_nvidia_official/frontend.npz",
                    "frontend.npz",
                ),
            ),
            BinaryAsset(
                dest_name="nemotron_diar_264_fp16.rknn",
                size_bytes=214854166,
                sha256="adb0bef4eeaf1d6fef7ea9fcb8e2b42cfa986be95a9f5837f8d4df376f35a2d2",
                rel_candidates=(
                    "nemotron/out_nvidia_official/nemotron_diar_264_fp16.rknn",
                    "nemotron_diar_264_fp16.rknn",
                ),
            ),
            BinaryAsset(
                dest_name="nemotron_diar_528_fp16.rknn",
                size_bytes=216922070,
                sha256="a6a508d69287a60c1ee064b07267268567dc5a2a106163e81812413db40a69c0",
                rel_candidates=(
                    "nemotron/out_nvidia_official/nemotron_diar_528_fp16.rknn",
                    "nemotron_diar_528_fp16.rknn",
                ),
            ),
        ),
    ),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def check_repo_model(spec: ModelSpec, models_root: Path = MODELS_ROOT) -> dict[str, Any]:
    """Validate tracked files, YAML front-matter, JSON configs, and README digest consistency."""
    mdir = models_root / spec.slug
    if not mdir.is_dir():
        raise FileNotFoundError(f"missing model directory: {mdir}")

    for rel in spec.required_repo_files:
        fp = mdir / rel
        if not fp.is_file() or fp.stat().st_size == 0:
            raise FileNotFoundError(f"{spec.slug}: missing or empty required file {rel}")

    readme_text = (mdir / "README.md").read_text(encoding="utf-8")
    if not readme_text.startswith("---\n") or "\n---\n" not in readme_text[4:]:
        raise ValueError(f"{spec.slug}: README.md is missing ModelScope YAML front-matter")

    cfg = json.loads((mdir / "configuration.json").read_text(encoding="utf-8"))
    if "framework" not in cfg or "task" not in cfg:
        raise ValueError(f"{spec.slug}: configuration.json must define 'framework' and 'task'")

    for side in sorted((mdir / "sidecars").glob("*.model.json")) if (mdir / "sidecars").is_dir() else []:
        sdoc = json.loads(side.read_text(encoding="utf-8"))
        if sdoc.get("format") != "wmic-model-sidecar.v1":
            raise ValueError(f"{spec.slug}: invalid sidecar format in {side.name}")

    for asset in spec.binary_assets:
        if asset.sha256 not in readme_text:
            raise ValueError(f"{spec.slug}: README.md does not document sha256 for {asset.dest_name}")

    return {
        "slug": spec.slug,
        "task": cfg["task"],
        "repo_files": len(spec.required_repo_files),
        "binary_assets": len(spec.binary_assets),
        "expected_binary_bytes": sum(a.size_bytes for a in spec.binary_assets),
    }


def resolve_binary_asset(asset: BinaryAsset, weights_root: Path, slug: str) -> Path:
    search_paths = [weights_root / slug / c for c in asset.rel_candidates] + [
        weights_root / c for c in asset.rel_candidates
    ]
    for candidate in search_paths:
        if candidate.is_file() and candidate.stat().st_size == asset.size_bytes:
            return candidate
    for candidate in search_paths:
        if candidate.is_file():
            actual = candidate.stat().st_size
            raise ValueError(
                f"{slug}/{asset.dest_name}: found {candidate} with size {actual} B "
                f"(expected {asset.size_bytes} B)"
            )
    tried = ", ".join(str(p) for p in search_paths[:4])
    raise FileNotFoundError(f"{slug}/{asset.dest_name}: not found under {weights_root} (tried {tried})")


def _place_file(src: Path, dst: Path, link_mode: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    resolved = src.resolve()
    if link_mode == "symlink":
        dst.symlink_to(resolved)
    elif link_mode == "hardlink":
        if os.stat(resolved).st_dev == os.stat(dst.parent).st_dev:
            os.link(resolved, dst)
        else:
            shutil.copy2(resolved, dst)
    elif link_mode == "copy":
        shutil.copy2(resolved, dst)
    else:
        raise ValueError(f"unsupported link_mode: {link_mode!r}")


def stage_one_model(
    spec: ModelSpec,
    *,
    weights_root: Path,
    stage_dir: Path,
    models_root: Path = MODELS_ROOT,
    link_mode: str = "symlink",
    verify_sha256: bool = True,
) -> dict[str, Any]:
    check_repo_model(spec, models_root=models_root)
    src_dir = models_root / spec.slug
    out_dir = stage_dir / spec.slug
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    staged_files: list[dict[str, Any]] = []
    for item in sorted(src_dir.rglob("*")):
        if item.is_dir() or "__pycache__" in item.parts or item.suffix == ".pyc":
            continue
        rel = item.relative_to(src_dir)
        dst = out_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(item, dst)
        staged_files.append({"path": str(rel), "size_bytes": dst.stat().st_size, "kind": "repo"})

    for asset in spec.binary_assets:
        src_bin = resolve_binary_asset(asset, weights_root, spec.slug)
        if verify_sha256:
            digest = sha256_file(src_bin)
            if digest != asset.sha256:
                raise ValueError(
                    f"{spec.slug}/{asset.dest_name}: SHA-256 mismatch on {src_bin}: "
                    f"got {digest}, expected {asset.sha256}"
                )
        else:
            digest = asset.sha256
        dst_bin = out_dir / asset.dest_name
        _place_file(src_bin, dst_bin, link_mode=link_mode)
        staged_files.append(
            {
                "path": asset.dest_name,
                "source": str(src_bin),
                "size_bytes": asset.size_bytes,
                "sha256": digest,
                "kind": "binary",
            }
        )

    manifest = {
        "slug": spec.slug,
        "staged_dir": str(out_dir),
        "link_mode": link_mode,
        "sha256_verified": verify_sha256,
        "files": staged_files,
    }
    manifest_path = stage_dir / f"{spec.slug}.manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def upload_staged_model(staged_dir: Path, *, owner: str, slug: str, visibility: int = 5) -> str:
    """Upload a verified staged directory to ModelScope Hub (called ONLY when `--upload` is set)."""
    from modelscope.hub.api import HubApi

    repo_id = f"{owner}/{slug}"
    token = os.environ.get("MODELSCOPE_API_TOKEN")
    api = HubApi()
    if token:
        api.login(token)
    try:
        api.create_model(model_id=repo_id, visibility=visibility, exist_ok=True)
    except Exception as exc:
        print(f"Note: create_model({repo_id}) returned {exc}; continuing with upload_folder.")
    api.upload_folder(
        repo_id=repo_id,
        folder_path=str(staged_dir),
        commit_message=f"Release {slug} RK3588 package",
        ignore_patterns=list(UPLOAD_IGNORE_PATTERNS),
    )
    return repo_id


def select_specs(target: str) -> list[ModelSpec]:
    if target == "all":
        return list(MODEL_SPECS.values())
    if target not in MODEL_SPECS:
        raise KeyError(f"unknown model {target!r}; choose 'all' or one of {sorted(MODEL_SPECS)}")
    return [MODEL_SPECS[target]]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="all", help="Model slug to stage/check, or 'all'.")
    ap.add_argument(
        "--check-repo-only",
        action="store_true",
        help="Validate tracked Model Cards, configs, sidecars, and licenses without binary weights.",
    )
    ap.add_argument("--weights-root", type=Path, default=None, help="Root directory holding compiled .rknn/.rkllm files.")
    ap.add_argument("--stage-dir", type=Path, default=REPO_ROOT / "dist" / "modelscope")
    ap.add_argument("--link-mode", default="symlink", choices=["symlink", "hardlink", "copy"])
    ap.add_argument("--skip-sha256", action="store_true", help="Check byte size only without hashing multi-GB files.")
    ap.add_argument(
        "--upload",
        action="store_true",
        help="Explicitly upload staged folders to ModelScope Hub (off by default!).",
    )
    ap.add_argument("--owner", default=None, help="ModelScope username/org (required only with --upload).")
    ap.add_argument(
        "--visibility",
        default="private",
        choices=sorted(VISIBILITY_MAP),
        help="ModelScope repo visibility when creating new repos with --upload (default: private).",
    )
    args = ap.parse_args()

    specs = select_specs(args.model)

    if args.check_repo_only:
        checked = [check_repo_model(s) for s in specs]
        print(json.dumps({"status": "ok", "mode": "check-repo-only", "models": checked}, indent=2))
        return

    if args.weights_root is None:
        ap.error("--weights-root is required unless --check-repo-only is passed")
    if args.upload and not args.owner:
        ap.error("--owner is required when --upload is passed")

    args.stage_dir.mkdir(parents=True, exist_ok=True)
    manifests = []
    uploaded_repos = []
    effective_link_mode = "hardlink" if args.upload and args.link_mode == "symlink" else args.link_mode
    vis_code = VISIBILITY_MAP[args.visibility]
    for spec in specs:
        m = stage_one_model(
            spec,
            weights_root=args.weights_root,
            stage_dir=args.stage_dir,
            link_mode=effective_link_mode,
            verify_sha256=not args.skip_sha256,
        )
        manifests.append(
            {
                "slug": spec.slug,
                "staged_dir": m["staged_dir"],
                "file_count": len(m["files"]),
            }
        )
        if args.upload:
            uploaded_repos.append(
                upload_staged_model(
                    Path(m["staged_dir"]),
                    owner=args.owner,
                    slug=spec.slug,
                    visibility=vis_code,
                )
            )

    print(
        json.dumps(
            {
                "status": "ok",
                "uploaded": args.upload,
                "uploaded_repos": uploaded_repos,
                "staged": manifests,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

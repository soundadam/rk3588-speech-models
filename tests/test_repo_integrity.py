"""Offline integrity, license, privacy, staging, and DSP/math tests for rk3588-speech-models."""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import py_compile
import re
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
MODELS_ROOT = REPO_ROOT / "models"

EXPECTED_SIDECAR_SHA256 = {
    "models/firered-asr2-ctc-rk3588/sidecars/sherpa-onnx-fire-red-asr2-ctc-zh_en-int8-2026-02-25.model.json": (
        865,
        "b3ed72dcec5419f6131d95c7e0ece000af6a73f3bc93f392b6039db1a0ab0d7b",
    ),
    "models/firered-asr2-ctc-rk3588/sidecars/firered-asr2-ctc-10s.model.json": (
        837,
        "2b918afd7caef96229a21bc7fd27599ac0360708aa7ad23d8f0abc71f9d708a4",
    ),
    "models/eres2netv2-zh-rk3588/sidecars/3dspeaker_speech_eres2netv2_sv_zh-cn_16k-common.model.json": (
        483,
        "4d509bc2ff4646c3391cfae06b16de1305104db550649e930174ab89a694b1fb",
    ),
    "models/eres2netv2-zh-rk3588/sidecars/eres2netv2-5s.model.json": (
        483,
        "ba09de8d801979e991ef37bc51268f6cfe32358d5bb5cef19466a07a81f2452f",
    ),
    "models/nemotron-diar-streaming-rk3588/sidecars/nemotron-diar.model.json": (
        911,
        "d131fb661ea0f8ca7fed39213ba12483a73c671afd38893d76b450edfb118637",
    ),
    "models/nemotron-diar-streaming-rk3588/sidecars/nemotron-diar-792.model.json": (
        911,
        "9e9aeaf50f0700dff4c23c5384cd3b8c3336044ba2acbaccde957ba07e75fffb",
    ),
}

# Build forbidden private tokens dynamically so this test file itself doesn't contain raw literals
_FORBIDDEN_PATTERNS = [
    re.compile(r"Fiber" + r"-SE", re.IGNORECASE),
    re.compile(r"kws-nihao" + r"-kaka", re.IGNORECASE),
    re.compile(r"\bopi5" + r"plus\b", re.IGNORECASE),
    re.compile(r"\bgpu" + r"8\b", re.IGNORECASE),
    re.compile(r"\bssh\s+" + r"elon\b", re.IGNORECASE),
    re.compile(r"elon:" + r"~", re.IGNORECASE),
    re.compile(r"/home/" + r"adam\b"),
]


def _load_module(name: str, rel_path: str):
    full_path = REPO_ROOT / rel_path
    parent = str(full_path.parent)
    added = False
    if parent not in sys.path:
        sys.path.insert(0, parent)
        added = True
    try:
        spec = importlib.util.spec_from_file_location(name, full_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        return mod
    finally:
        if added and sys.path and sys.path[0] == parent:
            sys.path.pop(0)


def _all_repo_files() -> list[Path]:
    out = []
    for p in sorted(REPO_ROOT.rglob("*")):
        if p.is_dir():
            continue
        if any(part in {".git", "__pycache__", ".pytest_cache", ".ruff_cache", "dist"} for part in p.parts):
            continue
        if p.suffix == ".pyc":
            continue
        out.append(p)
    return out


def test_python_syntax_and_zero_wmic_imports() -> None:
    py_files = [p for p in _all_repo_files() if p.suffix == ".py"]
    assert len(py_files) >= 12
    for py_path in py_files:
        py_compile.compile(str(py_path), doraise=True)
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("wmic"), f"{py_path} imports {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("wmic"), f"{py_path} imports from {node.module}"


def test_zero_private_leaks_across_repo() -> None:
    for path in _all_repo_files():
        text = path.read_text(encoding="utf-8", errors="ignore")
        for pat in _FORBIDDEN_PATTERNS:
            match = pat.search(text)
            assert match is None, f"private token {match.group(0)!r} leaked in {path.relative_to(REPO_ROOT)}"


def test_licenses_notices_and_byte_exact_sidecars() -> None:
    # Verbatim NVIDIA Open Model License notice requirement
    nemotron_notice = (MODELS_ROOT / "nemotron-diar-streaming-rk3588" / "NOTICE").read_text(encoding="utf-8")
    assert "Licensed by NVIDIA Corporation under the NVIDIA Open Model License" in nemotron_notice
    nemotron_lic = (MODELS_ROOT / "nemotron-diar-streaming-rk3588" / "NVIDIA-OPEN-MODEL-LICENSE.txt").read_text(
        encoding="utf-8"
    )
    assert "NVIDIA Open Model License Agreement" in nemotron_lic

    # Verbatim FunASR Model License requirement for SenseVoice
    sv_lic = (MODELS_ROOT / "sensevoice-2024-rk3588" / "MODEL_LICENSE").read_text(encoding="utf-8")
    assert "Model Open Source License Agreement" in sv_lic

    # Byte-exact deployed sidecars
    for rel, (exp_bytes, exp_sha) in EXPECTED_SIDECAR_SHA256.items():
        raw = (REPO_ROOT / rel).read_bytes()
        assert len(raw) == exp_bytes, f"{rel}: size {len(raw)} != {exp_bytes}"
        assert hashlib.sha256(raw).hexdigest() == exp_sha, f"{rel}: sha256 mismatch"


def test_stage_modelscope_repo_check_and_staging(tmp_path: Path) -> None:
    stager = _load_module("stage_modelscope", "scripts/stage_modelscope.py")
    assert len(stager.MODEL_SPECS) == 5
    assert stager.VISIBILITY_MAP == {"private": 1, "public": 5}
    for spec in stager.MODEL_SPECS.values():
        info = stager.check_repo_model(spec)
        assert info["binary_assets"] >= 2

    # Test local staging + SHA-256 verification using a synthetic copy of eres2netv2-zh-rk3588
    import shutil

    payload_a = b"synthetic-rknn-3s-payload"
    payload_b = b"synthetic-rknn-5s-payload"
    sha_a = hashlib.sha256(payload_a).hexdigest()
    sha_b = hashlib.sha256(payload_b).hexdigest()

    fake_models_root = tmp_path / "models"
    shutil.copytree(MODELS_ROOT / "eres2netv2-zh-rk3588", fake_models_root / "eres2netv2-zh-rk3588")
    readme_p = fake_models_root / "eres2netv2-zh-rk3588" / "README.md"
    readme_p.write_text(readme_p.read_text(encoding="utf-8") + f"\n<!-- {sha_a} {sha_b} -->\n", encoding="utf-8")

    weights_root = tmp_path / "weights"
    (weights_root / "spk").mkdir(parents=True)
    (weights_root / "spk" / "eres2netv2_3s_fp16.rknn").write_bytes(payload_a)
    (weights_root / "spk" / "eres2netv2_5s_fp16.rknn").write_bytes(payload_b)

    good_spec = stager.ModelSpec(
        slug="eres2netv2-zh-rk3588",
        required_repo_files=stager.MODEL_SPECS["eres2netv2-zh-rk3588"].required_repo_files,
        binary_assets=(
            stager.BinaryAsset("eres2netv2_3s_fp16.rknn", len(payload_a), sha_a, ("spk/eres2netv2_3s_fp16.rknn",)),
            stager.BinaryAsset("eres2netv2_5s_fp16.rknn", len(payload_b), sha_b, ("spk/eres2netv2_5s_fp16.rknn",)),
        ),
    )
    manifest = stager.stage_one_model(
        good_spec,
        weights_root=weights_root,
        stage_dir=tmp_path / "stage_ok",
        models_root=fake_models_root,
        link_mode="copy",
        verify_sha256=True,
    )
    saved_manifest = json.loads((tmp_path / "stage_ok" / "eres2netv2-zh-rk3588.manifest.json").read_text("utf-8"))
    assert saved_manifest["slug"] == manifest["slug"] == "eres2netv2-zh-rk3588"

    # Corrupt binary content while keeping byte size identical -> must reject SHA-256 mismatch
    (weights_root / "spk" / "eres2netv2_5s_fp16.rknn").write_bytes(b"X" * len(payload_b))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        stager.stage_one_model(
            good_spec,
            weights_root=weights_root,
            stage_dir=tmp_path / "stage_bad",
            models_root=fake_models_root,
            link_mode="copy",
            verify_sha256=True,
        )


def test_firered_infer_math() -> None:
    fr = _load_module("firered_infer", "models/firered-asr2-ctc-rk3588/infer_rknn.py")
    assert fr.frames_for(fr.samples_for(500)) == 500
    feats = np.arange(240, dtype=np.float32).reshape(3, 80)
    padded = fr.pad_edge(feats, 6)
    assert padded.shape == (1, 6, 80)
    np.testing.assert_array_equal(padded[0, 3], feats[2])

    tokens = ["<blk>", "<sil>", "\u2581hello", "\u2581world", "你好"]
    decoded = fr.ctc_greedy(np.array([0, 1, 2, 2, 0, 3, 4, 4]), tokens)
    assert decoded == "hello world你好"

    calls: list[int] = []
    b5 = fr.BucketRuntime(500, lambda x: (calls.append(x.shape[1]), np.array([[2, 3] + [0] * 123]))[1])
    b10 = fr.BucketRuntime(1000, lambda x: (calls.append(x.shape[1]), np.array([[4] + [0] * 249]))[1])
    asr = fr.FireRedRknnASR(
        [b5, b10],
        tokens,
        np.zeros(80, dtype=np.float32),
        np.ones(80, dtype=np.float32),
        feature_fn=lambda pcm, _sr: np.ones((fr.frames_for(len(pcm)), 80), dtype=np.float32),
    )
    assert asr.transcribe(np.zeros(16000 * 3, dtype=np.float32)) == "hello world"
    assert calls == [500]


def test_qwen3_asr_window_packing_and_numpy_mel() -> None:
    qw = _load_module("qwen3_infer", "models/qwen3-asr-1.7b-rk3588/infer_rk3588.py")
    assert qw.chunk_out_len(100) == 13
    mel = np.ones((128, 950), dtype=np.float32)
    wins = qw.pack_windows(mel, 950, n_chunks=8)
    assert len(wins) == 2
    ch0, mk0, vt0 = wins[0]
    assert ch0.shape == (8, 1, 128, 100)
    assert mk0.shape == (1, 1, 104, 104)
    assert vt0 == 104
    assert float(mk0.min()) == 0.0
    _, mk1, vt1 = wins[1]
    assert vt1 == qw.chunk_out_len(100) + qw.chunk_out_len(50)
    assert float(mk1[0, 0, 0, vt1 - 1]) == 0.0
    assert float(mk1[0, 0, 0, vt1]) == -10000.0

    t = np.linspace(0.0, 2.0, 32000, endpoint=False, dtype=np.float32)
    sine = 0.2 * np.sin(2.0 * np.pi * 440.0 * t)
    log_mel, flen = qw.numpy_whisper_log_mel_128(sine)
    assert log_mel.shape[0] == 128
    assert flen == 200
    assert np.isfinite(log_mel).all()

    lang, txt = qw.parse_asr_output("language Chinese<asr_text>今天下午开会。")
    assert (lang, txt) == ("Chinese", "今天下午开会。")


def test_eres2netv2_overlap_embedding() -> None:
    er = _load_module("eres2_infer", "models/eres2netv2-zh-rk3588/infer_rknn.py")
    b3 = er.BucketRuntime(300, lambda x: np.ones((1, 192), dtype=np.float32) * (1.0 + float(x.mean())))
    b5 = er.BucketRuntime(500, lambda x: np.arange(1, 193, dtype=np.float32).reshape(1, 192))
    emb = er.ERes2NetV2RknnEmbedder(
        [b3, b5],
        feature_fn=lambda pcm, _sr: np.random.default_rng(0).standard_normal((len(pcm) // 160, 80)).astype(np.float32),
    )
    v_short = emb.embed(np.zeros(16000 * 2, dtype=np.float32))
    v_long = emb.embed(np.zeros(16000 * 12, dtype=np.float32))
    assert v_short.shape == (192,)
    assert v_long.shape == (192,)
    assert pytest.approx(float(np.linalg.norm(v_long)), rel=1e-5) == 1.0
    assert pytest.approx(er.cosine_similarity(v_long, v_long), rel=1e-5) == 1.0


def test_sensevoice_lfr_and_nan_self_healing() -> None:
    sv = _load_module("sv_infer", "models/sensevoice-2024-rk3588/infer_rknn.py")
    lfr_5s = sv.apply_lfr(np.ones((498, 80), dtype=np.float32))
    assert lfr_5s.shape == (83, 560)

    tokens = ["<blk>", "<|zh|>", "<|NEUTRAL|>", "<|Speech|>", "<|withitn|>", "你", "好"]
    attempts: list[float] = []

    def _mock_runner(x: np.ndarray) -> np.ndarray:
        tail_energy = float(np.abs(x[0, -1]).sum())
        attempts.append(tail_energy)
        if len(attempts) == 1:
            # Simulate NaN -> ArgMax all-zero collapse on edge-padded attempt
            return np.zeros((1, 87), dtype=np.int64)
        return np.array([[1, 2, 3, 4, 5, 5, 0, 6] + [0] * 79], dtype=np.int64)

    asr = sv.SenseVoiceRknnASR(
        [sv.BucketRuntime(83, _mock_runner)],
        tokens,
        np.zeros(560, dtype=np.float32),
        np.ones(560, dtype=np.float32),
        feature_fn=lambda _pcm, _sr: np.ones((120, 80), dtype=np.float32),
    )
    rich = asr.transcribe_rich(np.zeros(16000 * 2, dtype=np.float32))
    assert len(attempts) == 2  # automatically retried with zero-pad!
    assert attempts[0] > 0.0 and attempts[1] == 0.0
    assert rich["language_tag"] == "<|zh|>"
    assert rich["text"] == "你好"


def test_nemotron_aosc_and_streaming_equivalence() -> None:
    nm = _load_module("nemotron_infer", "models/nemotron-diar-streaming-rk3588/infer_rknn.py")
    rng = np.random.default_rng(7)
    fe = nm.NemotronFrontend(
        window=np.hanning(400).astype(np.float32),
        fb=np.abs(rng.standard_normal((128, 257)).astype(np.float32)) * 0.01,
        pre_encode_w=(rng.standard_normal((512, 1024)) * 0.02).astype(np.float32),
        sil_emb=np.zeros(512, dtype=np.float32),
        spkcache_len=64,
        chunk_len=16,
        num_spks=8,
    )

    # Test AOSC cache compression from 90 tokens down to 64
    embs = rng.standard_normal((90, 512)).astype(np.float32)
    preds = rng.uniform(0.0, 1.0, size=(90, 8)).astype(np.float32)
    c_emb, c_pred = nm.compress_spkcache(embs, preds, fe.sil_emb, 64)
    assert c_emb.shape == (64, 512)
    assert c_pred.shape == (64, 8)

    # Deterministic mock Sortformer bucket respecting valid_mask
    def _mock_step(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
        # Output depends only on each token's own embedding so streaming == offline chunked
        token_score = 1.0 / (1.0 + np.exp(-x[0, :, :8] * mask[0, :, None]))
        return np.repeat(token_score[:, None, :], 8, axis=1).reshape(1, x.shape[1] * 8, 8).astype(np.float32)

    buckets = [nm.NemotronBucket(128, _mock_step), nm.NemotronBucket(256, _mock_step)]
    pcm = rng.standard_normal(16000 * 6).astype(np.float32) * 0.1

    offline = nm.StreamingNemotronDiarizer(
        buckets, fe, spkcache_len=64, fifo_len=16, chunk_len=10, rc_len=6, update_period=16
    )
    act_off, _ = offline.activity(pcm)

    stream = nm.NemotronStream(
        buckets, fe, spkcache_len=64, fifo_len=16, chunk_len=10, rc_len=6, update_period=16
    )
    chunks = [stream.push(pcm[i : i + 4000]) for i in range(0, len(pcm), 4000)]
    chunks.append(stream.finish())
    act_stream = np.concatenate([c for c in chunks if len(c)], axis=0)

    assert act_off.shape == act_stream.shape
    np.testing.assert_allclose(act_off, act_stream, atol=1e-5)

    synth_act = np.zeros((100, 8), dtype=np.float32)
    synth_act[10:60, 2] = 0.9
    turns = nm.turns_from_activity(synth_act, 0.01, threshold=0.5, min_turn_ms=250)
    assert len(turns) == 1
    assert turns[0].speaker == "S2"
    assert "SPEAKER test 1 0.100 0.500" in turns[0].to_rttm("test")

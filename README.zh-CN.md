# RK3588 语音模型集（`RKNN` & `RKLLM`）

简体中文 | [English](README.md) · [NPU 算子与图改写](docs/npu-graph-rewrites.zh-CN.md) · [系统架构博文](https://soundadam.com/zh/blog/rk3588-speech-pipeline/) · [ModelScope 合集](https://modelscope.cn/profile/soundadam)

面向 **Rockchip RK3588 NPU**（3 核共 6 TOPS）的五款生产验证语音模型集合，包含可复现的计算图改写导出脚本、零 PyTorch / 零 NeMo 依赖的独立 Python 推理运行时，以及在 **Orange Pi 5 Plus（RK3588，16 GB LPDDR4x）** 真板上的实测基线。

## 模型矩阵与真板实测

ASR 精度统一评测于 AliMeeting 115 条真实远场桌面麦会议语音（总长 `657.7 s`，`<= 10 s` 子集 `371.7 s`）；声纹与说话人日志在 RK3588 真板上直接对拍上游 FP32 ONNX / PyTorch 参考输出。

| 模型包目录 | 任务 | 上游基座 | RK3588 形态与静态桶 | 真板耗时 | NPU RTF | 精度 / 数值对齐 | 权重许可证 |
| :--- | :--- | :--- | :--- | ---: | ---: | :--- | :--- |
| [`models/firered-asr2-ctc-rk3588`](./models/firered-asr2-ctc-rk3588) | 中英双语 ASR | `FireRedASR2-CTC` (~720M) | FP16 RKNN（`5 s` / `10 s`，`v3_allfuse`） | `724.5 ms` (`core2`)<br>`626.8 ms` (`3-core`) | `0.225`<br>`0.195` | **17.13% CER**（`<=10s` `15.47%`，对齐 CPU INT8） | Apache-2.0 |
| [`models/qwen3-asr-1.7b-rk3588`](./models/qwen3-asr-1.7b-rk3588) | 多模态 LLM ASR | `Qwen/Qwen3-ASR-1.7B` (~2.0B) | `8 s` FP16 RKNN 编码器 + `W8A8_G128` `RKLLM 1.3.1` | `182.7 ms` / 8s + `15.79 tok/s` | `0.814`（`>=4s` `0.655`） | **17.83% CER**（较 1s FP16 降 0.60 pp，省 `1.58 GB` RSS） | Apache-2.0 |
| [`models/eres2netv2-zh-rk3588`](./models/eres2netv2-zh-rk3588) | 声纹提取（192 维） | `3D-Speaker ERes2NetV2` | FP16 RKNN（`3 s` / `5 s`） | `79.7 ms` (`3 s`)<br>`131.0 ms` (`5 s`) | `0.027`<br>`0.026` | **`cos = 1.00000`** vs FP32 ONNX（`max_diff < 8e-4`） | Apache-2.0 |
| [`models/sensevoice-2024-rk3588`](./models/sensevoice-2024-rk3588) | 多语 ASR + LID/SER/AED | `FunAudioLLM/SenseVoice-Small` | FP16-safe RKNN（`5 s` / `10 s` + 尾 `ArgMax`） | `119.7 ms` (`5 s`)<br>`239.6 ms` (`10 s`) | `0.037` | **21.74% CER**（空串 `0 / 115`，直编为 `55 / 115`） | FunASR Model v1.1（代码 Apache-2.0） |
| [`models/nemotron-diar-streaming-rk3588`](./models/nemotron-diar-streaming-rk3588) | 流式 8 说话人日志 | `nvidia/Nemotron-3-Diarization`（官方原版） | FP16 RKNN（`264` / `528` tok）+ NumPy `frontend.npz` | `215 ms` (`21.1 s`) | `<= 0.046` | **99.970% 10 ms 帧一致率** vs FP32 PyTorch | NVIDIA Open Model License |

## ModelScope 预编译权重

经各子目录 `README.md` 内 SHA-256 校验通过的预编译 `.rknn` / `.rkllm` 权重托管在 ModelScope [`soundadam`](https://modelscope.cn/profile/soundadam)：

| ModelScope 仓库 | 下载命令 |
| :--- | :--- |
| [`soundadam/firered-asr2-ctc-rk3588`](https://modelscope.cn/models/soundadam/firered-asr2-ctc-rk3588) | `modelscope download --model soundadam/firered-asr2-ctc-rk3588 --local_dir ./firered-asr2-ctc-rk3588` |
| [`soundadam/qwen3-asr-1.7b-rk3588`](https://modelscope.cn/models/soundadam/qwen3-asr-1.7b-rk3588) | `modelscope download --model soundadam/qwen3-asr-1.7b-rk3588 --local_dir ./qwen3-asr-1.7b-rk3588` |
| [`soundadam/eres2netv2-zh-rk3588`](https://modelscope.cn/models/soundadam/eres2netv2-zh-rk3588) | `modelscope download --model soundadam/eres2netv2-zh-rk3588 --local_dir ./eres2netv2-zh-rk3588` |
| [`soundadam/sensevoice-2024-rk3588`](https://modelscope.cn/models/soundadam/sensevoice-2024-rk3588) | `modelscope download --model soundadam/sensevoice-2024-rk3588 --local_dir ./sensevoice-2024-rk3588` |
| [`soundadam/nemotron-diar-streaming-rk3588`](https://modelscope.cn/models/soundadam/nemotron-diar-streaming-rk3588) | `modelscope download --model soundadam/nemotron-diar-streaming-rk3588 --local_dir ./nemotron-diar-streaming-rk3588` |

## RK3588 三核异构并行分配

RK3588 暴露三颗独立 2 TOPS NPU 核（`NPU_CORE_0`、`NPU_CORE_1`、`NPU_CORE_2`）、四颗 Cortex-A76 与四颗 Cortex-A55。由于上述 RKNN 模型均可单核运行且宿主 CPU 占用极低，常规多人会议链路可直接三核并发执行：

| 硬件单元 | 会议链路角色 | 绑定模型 | 内存 / 吞吐 |
| :--- | :--- | :--- | :--- |
| **NPU Core 0** | 流式 8 说话人日志（`10 ms` 帧 + AOSC 缓存） | `nemotron-diar-streaming-rk3588` | ~220 MB CMA，RTF `0.046` |
| **NPU Core 1** | 192 维目标声纹提取与外部干净锚点比对 | `eres2netv2-zh-rk3588` | ~40 MB CMA，`79.7 ms` / 3 s |
| **NPU Core 2** | 中英高准度 Conformer-CTC 转写 | `firered-asr2-ctc-rk3588` | ~1.43 GB CMA，`724.5 ms` / 5 s |
| **Cortex-A55 / A76** | Silero VAD、Opus/SQLite WAL 缓冲、STFT / Fbank 与 AOSC 更新 | Pure NumPy + `kaldi-native-fbank` | `< 15%` 单核 CPU |

在 Orange Pi 5 Plus 上执行三核并发压测（Core 0 分人 + Core 1 声纹 + Core 2 FireRed 转写），端到端墙钟耗时 **`2.80 s`**，无热降频与 CMA 分配故障。离线长上下文精转时，可将 `qwen3-asr-1.7b-rk3588` 绑定至全部三颗 NPU 核（`core012`）与 Cortex-A76（`performance` 调频，峰值 RSS `3.56 GB`）。

## 四项 RK3588 NPU 算子与量化改写摘要

完整定位过程、代码参数与实测曲线见 **[`docs/npu-graph-rewrites.zh-CN.md`](docs/npu-graph-rewrites.zh-CN.md)**：

1. **量化分化**：RK3588 无 `w8a16`，`w8a8` 会令非自回归声学编码器崩溃（FireRed ~100% CER，SenseVoice > 96% CER），因此声学编码器保留 FP16；自回归 LLM 解码器改用 `RKLLM 1.3.1` 分组量化 `W8A8_G128`（Qwen3-ASR-1.7B 远场 CER `17.83%`，省 `1.58 GB` RSS）。
2. **Pre-LN 二幂次指数平移**：利用 `LN(2^-k · x) == LN(x)` 原地改写 `Mul(1.0)`（`1/256`、`1/64`、`1/16`），配合 `eps = 1e-4` 与边缘帧填充 `pad_edge`，零开销消除深层残差 FP16 平方和溢出。
3. **硬件 `exSwish` 查表负尾门控**：RK3588 硬件 `exSwish` LUT 将 `x < -5.81` 钳位为 `-0.01747`，在 FireRed 5120 维 FFN 中累加直流偏置令真板 CER 升至 `29.66%`；在 4D `NCHW` 域拼接 `Clip(0.5 * x + 3.9, 0.0, 1.0)` 即可不关融合将 CER 拉回 `17.13%`。
4. **4D `Conv1x1` + 图尾 `ArgMax`**：将 3D `MatMul` 投影改写为 4D 1×1 卷积并在图尾融合 `ArgMax`，把 `17–19 MB` FP32 logits 压成 `< 1 KB` token ID，SenseVoice 10 s 桶耗时由 `493.1 ms` 降至 `239.6 ms`。

## 仓库目录结构

```text
rk3588-speech-models/
├── LICENSE                                      # 仓库代码默认许可（Apache-2.0）
├── pyproject.toml                               # 开发与测试配置（pytest, ruff, numpy）
├── docs/
│   ├── npu-graph-rewrites.zh-CN.md              # NPU 算子定位与计算图改写文档（中文）
│   ├── npu-graph-rewrites.md                    # NPU 算子定位与计算图改写文档（English）
│   └── assets/                                  # Pre-LN / DMA 与 exSwish 查表实测图
├── models/
│   ├── firered-asr2-ctc-rk3588/                 # FireRedASR2-CTC v3_allfuse (5s / 10s RKNN)
│   ├── qwen3-asr-1.7b-rk3588/                   # Qwen3-ASR-1.7B (8s FP16 RKNN + W8A8_G128 RKLLM)
│   ├── eres2netv2-zh-rk3588/                    # 3D-Speaker ERes2NetV2 (3s / 5s FP16 RKNN)
│   ├── sensevoice-2024-rk3588/                  # SenseVoice-2024 (5s / 10s FP16-safe + ArgMax)
│   └── nemotron-diar-streaming-rk3588/          # 官方 Nemotron-3-Diarization (264 / 528 RKNN)
├── scripts/
│   └── stage_modelscope.py                      # 本地 ModelScope 打包与 SHA-256 校验脚本
└── tests/
    └── test_repo_integrity.py                   # 离线完整性、许可证、sidecar 与 DSP 数学测试
```

## 校验与测试

```bash
python3 scripts/stage_modelscope.py --check-repo-only
pytest -q
ruff check .
```

## 许可证摘要

- 本仓库编写的导出脚本、独立推理运行时与校验元数据均采用 **[Apache License 2.0](./LICENSE)**。
- 各子目录附带上游原始许可与 `NOTICE` 文件：
  - `firered-asr2-ctc-rk3588`、`qwen3-asr-1.7b-rk3588`、`eres2netv2-zh-rk3588`：**Apache License 2.0**。
  - `sensevoice-2024-rk3588`：权重遵循 **FunASR Model Open Source License Agreement v1.1**（`MODEL_LICENSE`）；代码采用 Apache-2.0（`LICENSE-CODE`）。
  - `nemotron-diar-streaming-rk3588`：直接导出自 NVIDIA 官方 `nvidia/Nemotron-3-Diarization`，遵循 **NVIDIA Open Model License**（`NVIDIA-OPEN-MODEL-LICENSE.txt`）；代码采用 Apache-2.0（`LICENSE-CODE`）。

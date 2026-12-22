# RK3588 NPU 算子定位与计算图改写

简体中文 | [English](npu-graph-rewrites.md) · [返回仓库主页](../README.zh-CN.md) · [系统架构博文](https://soundadam.com/zh/blog/rk3588-speech-pipeline/)

本文记录将五款语音模型（FireRedASR2-CTC、Qwen3-ASR-1.7B、SenseVoice-Small、Nemotron-3-Diarization、3D-Speaker ERes2NetV2）移植到 Rockchip RK3588 6 TOPS NPU（`rknn-toolkit2 2.5.0` / `librknnrt 2.5.0` + `RKLLM 1.3.1`）时的算子边界定位、计算图改写脚本参数与真板实测对照。

直接把上游 PyTorch 或 ONNX 权重送进 `rknn-toolkit2` 编译上板，只有纯 `Conv2d` + `BatchNorm2d` 结构的 ERes2NetV2 一次通过（与 FP32 ONNX 余弦相似度 1.00000）。其余四款基于深层 Transformer、Conformer 或 SAN-M 的模型依次暴露了量化模式分化、深层 Pre-LN FP16 方差溢出、硬件融合指令 `exSwish` 查表截断与大词表 CTC 输出 DMA 四类问题。

---

## 1. 五款模型的真板基线

四类改写落地后，五款模型在 Orange Pi 5 Plus（RK3588 16 GB LPDDR4x）上均以零 CPU 回退算子运行，AliMeeting 115 条远场会议语音（657.7 s）与数值对拍基线如下：

| 模型 | 导出形态与静态桶 | 真板耗时 / 速率 | NPU RTF | 远场精度 / 数值一致率 |
|---|---|---|---|---|
| FireRedASR2-CTC | FP16 RKNN（5 s / 10 s 桶，`v3_allfuse`） | 724.5 ms (1c) / 626.8 ms (3c) | 0.225 / 0.195 | **17.13% CER**（CPU INT8 17.15%） |
| Qwen3-ASR-1.7B | 8 s FP16 RKNN 编码器 + `W8A8_G128` RKLLM 1.3.1 | 182.7 ms (8 s 编码) / 15.79 tok/s | 0.655 (≥ 4 s) / 0.814 (全集) | **17.83% CER**（较 1 s FP16 降 0.60 pp，省 1.58 GB RSS） |
| SenseVoice-2024 (Small) | FP16 RKNN（5 s / 10 s + 尾 `ArgMax`） | 119.7 ms (5 s) / 239.6 ms (10 s) | 0.037 | **21.74% CER**（FP32 21.66%，空串 0 / 115） |
| Nemotron-3-Diarization | FP16 RKNN（264 / 528 tok）+ NumPy 前端 | 215.0 ms (21.1 s) | ≤ 0.046（45.3 s 会议） | **99.970%**（10 ms 帧一致率 vs. FP32 PyTorch） |
| 3D-Speaker ERes2NetV2 | FP16 RKNN（3 s / 5 s 桶） | 79.7 ms (3 s) / 131.0 ms (5 s) | 0.027 / 0.026 | **cos = 1.00000**（`max_diff < 8e-4`） |

---

## 2. 量化分化：声学编码器与 LLM 解码器

`rknn-toolkit2` 的仅权重量化 `w8a16` 只面向 RK3576 与 RV1126B 硬件；RK3588 只支持 FP16 与全整数量化 `w8a8`。

- **非自回归声学编码器必须保留 FP16**：拿真实远场语音校准集对 FireRedASR2-CTC 与 SenseVoice-Small 做 `w8a8` 量化，在 AliMeeting 115 条样本上均失效（SenseVoice CER > 96%，FireRedASR2-CTC 接近 100%）。Conformer / SAN-M 混有深度卷积、FSMN 与全局注意力，通道与帧间激活极值跨度达数百倍，A8 对称截断会抹平弱能量辅音与 CTC blank 边界。由于上游 FireRedASR2-CTC 仅发布 INT8 ONNX，[`models/firered-asr2-ctc-rk3588/export_rknn.py`](../models/firered-asr2-ctc-rk3588/export_rknn.py) 先将 `MatMulInteger` 与 `ConvInteger` 反量化还原为 FP32 权重再编译为 FP16。
- **多模态语音大模型按子网拆精度**：社区早期 RK3588 移植把 Qwen3-ASR-1.7B 切成 1.0 s 碎块并配 FP16 RKLLM 1.2.3，峰值 RSS 达 5,140 MB，解码 9.2 tok/s（RTF 1.075 慢于实时），远场 CER 18.43%。[`models/qwen3-asr-1.7b-rk3588/`](../models/qwen3-asr-1.7b-rk3588/) 将两段拆开处理：
  1. **原生 8.0 s 整窗 FP16 音频塔**：保留上游 8 块 `Conv2d` 前端（`[8, 1, 128, 100]` → 104 个音频 token）与完整 104×104 双向注意力（与 PyTorch 余弦相似度 0.999999）。导出时把注意力缩放系数 `1/sqrt(64) = 0.125` 拆为 `0.25 × 0.5` 预乘进 `q_proj` 与 `k_proj` 权重及偏置，去掉 24 个逐层 `Mul` 并防止 `Q @ K^T` 在 FP16 下溢出，8 s 编码从 717.0 ms 降至 **182.7 ms**（快 3.9×）。前端用纯 NumPy 复现 128 维 Slaney `WhisperFeatureExtractor`（cos = 1.0000000）。
  2. **`RKLLM 1.3.1` 分组量化 `W8A8_G128` 解码器**：纯音频输入下三维 MRoPE 三轴位置 ID 完全相同，导出时设 `rope_scaling = None` 退化为标准一维 RoPE，配合 `embed_flash=1` 与 24 条多语种多模态 embedding 校准。解码速率提升至 **15.79 tok/s**（Prefill 100.8 tok/s），峰值 RSS 从 5,140 MB 降至 3,560 MB（-1.58 GB），远场 CER 落在 **17.83%**（GPU BF16 参考 17.30%）。

> **低功耗与调频注记**：其余四款单次前向的 RKNN 声学模型在 Linux 默认 `schedutil`（A76 408 MHz 低功耗底频）下即可稳定发挥 NPU 算力；仅 Qwen3-ASR-1.7B 的自回归 RKLLM 逐 token 解码受每次 NPU 中断后的宿主回调拖累（`schedutil` 408 MHz 全集 RTF 0.814）。建议整机默认保持 `schedutil`，仅在显式跑 Qwen3-ASR-1.7B 且对速度敏感时按需拉升 A76 频率（`policy4` / `policy6` 设为 `performance` 后 ≥ 4 s 语音 RTF 降至 **0.655**）。

---

## 3. 深层 Pre-LN 的 FP16 溢出与零填充 NaN

直接编译 FP16 时，SenseVoice-Small（50 层 SAN-M 主栈 + 20 层 `tp_encoders` 并行栈）在 115 条远场录音中出现 **55 条空串**（CER 68.59%），31 层 Nemotron 全图输出 NaN。

根因在于 Pre-LN 残差流 $x_{l+1} = x_l + f(\mathrm{LN}(x_l))$ 跨层累加从未归一化：
- SenseVoice 第 44 层（`encoders.43`）残差幅值 `max|x|` 达 ~40,000，进入下一层 `LayerNorm` 计算 `(x - μ)²` 时平方项达 **1.58 × 10⁹**，突破 IEEE 754 FP16 上限 65,504 溢出成 `Inf`，继而扩散为全图 `NaN`。
- Nemotron 第 30 层残差幅值约 605，方差约 3.66 × 10⁵，同样超过 FP16 上限 5.6 倍。

![Pre-LN 二幂次指数平移与 4D Conv 1×1 + ArgMax 图改写对照](assets/preln-dma-surgery.zh.svg)

利用 `LayerNorm` 的正齐次性 $\mathrm{LN}(\alpha x) \equiv \mathrm{LN}(x)$（当 $\alpha^2 \sigma^2 \gg \varepsilon$），取精确二幂次 $\alpha = 2^{-k}$ 仅减去 IEEE 754 指数位，不引入尾数舍入误差。SenseVoice 上游 ONNX 在每处残差合流点原本自带恒等节点 `Mul(1.0)`，原地改常量即可实现零新增算子：

```python
# models/sensevoice-2024-rk3588/export_rknn.py
ALPHA_STACK1 = 1.0 / 256.0  # 主栈 50 层（100 个分支）：Layer 44 Pow(2) 1.58e9 -> 24,200
ALPHA_STACK2 = 1.0 / 64.0   # 并行栈 20 层（40 个分支 + 入口）：Pow(2) 7.9e7 -> 19,500
LN_EPS_FLOOR = 1e-4         # 高于 FP16 最小正规数 6.1e-5，防止次正规数下溢引发 0/0 = NaN
```

同步补齐两处边界：将全图 `LayerNorm` 的 `eps` 从 `1e-12` 抬高至 `1e-4`；短语音进入静态桶时改为重复最后一帧有效特征（`pad_edge`）替代全零填充，避免全零帧均值方差同为 0 触发 `0/0 = NaN` 并经自注意力污染有效帧（SenseVoice 运行时另带 4 前缀标签校验与自动回退自愈）。改写后 SenseVoice 空串从 55/115 归零（CER 21.74%，FP32 为 21.66%）；Nemotron 按 `α = 1/16` 缩放 `embed_norm`、`attn.out_proj` 与 `ffn.net.3` 后，10 ms 帧级活跃度与 FP32 PyTorch 一致率达 **99.970%**。

---

## 4. 硬件 `exSwish` 查表截断与 4D 线性门控

补齐 Pre-LN 重缩放后，FireRedASR2-CTC（720M，16 层 Conformer，32 个 `d_ff = 5120` 的 FFN）在 `rknn-toolkit2` 的 x86 FP16 模拟器上测得 **17.13% CER**（对齐 CPU INT8 的 17.15%），但同一份 `.rknn` 上真板后退化至 **29.66% CER**，全程无 NaN 与报错。

对 16 层网络做真板二分拆网后，误差收敛在 RK3588 硬件融合指令 `exSwish` 上：数学上的 $\mathrm{SiLU}(x) = x \cdot \sigma(x)$ 在 $x \to -\infty$ 时指数衰减趋零，而硬件 `exSwish` 查找表（LUT）在 $x = -5.81$ 截断，将所有 $x < -5.81$ 的输入钳位为常数 **-0.01747**。FireRed 5120 维 FFN 中超过 90% 的预激活落在 `[-35, -6]`，四千多个通道持续向残差流注入直流偏置。

![RK3588 硬件 exSwish 查表负尾截断与 4D 线性门控对照](assets/exswish-lut.zh.svg)

关闭编译器网格融合规则（禁融合版）可把 CER 拉回 17.13%，但全图多出 **241 个 `Transpose` 节点**，5 s 桶单核耗时由 724.5 ms 增至 884.5 ms（+160 ms）。[`models/firered-asr2-ctc-rk3588/export_rknn.py`](../models/firered-asr2-ctc-rk3588/export_rknn.py) 的 `v3_allfuse` 方案保留全部融合规则，直接在 4D `NCHW` 域为每处 `Swish(x)` 拼接三算子分段线性负尾门控：

```python
# gate(x) = Clip(0.5 * x + 3.9, 0.0, 1.0)
#   x >= -5.8 : gate = 1.0（保留硬件 exSwish 有效区间）
#   x <= -7.8 : gate = 0.0（归零 -0.01747 钳位负尾）
#   [-7.8, -5.8] 线性过渡，全程 4D NCHW，0 CPU fallback，0 融合禁用
SWISH_GATE_SLOPE = 0.5
SWISH_GATE_BIAS = 3.9
```

真板 CER 稳定在 **17.13%**，5 s 桶单核耗时 **724.5 ms**（三核 **626.8 ms**，RTF 0.195）。

---

## 5. 4D Conv 1×1 重写与图尾 `ArgMax`

RK3588 NPU 内部特征图采用 4D 分块布局 `NC1HWC2`。Transformer 导出的 3D `[1, T, D]` `MatMul` 会触发隐式 4D ↔ 3D 重排；更大的瓶颈在尾部大词表 CTC 输出：

- SenseVoice 词表 25,055，10 s 桶回传 `[1, 170, 25055]` FP32 logits 每次需经 DMA 搬运 **17.1 MB** 并由 CPU 扫描 426 万个浮点数。
- FireRedASR2-CTC 词表 8,667，单次传出约 **19.4 MB** 浮点矩阵。

贪心 CTC 解码只需要每帧最大值索引。将 3D `MatMul + Add` 改写为 `[1, C, 1, T]` 上的 4D `NCHW` 1×1 卷积，并在图尾直接接入 `ArgMax`（在 FireRed `axis=1` 上命中 `librknnrt` NEON 快路径），单次输出从 17.1–19.4 MB 压缩至 **348–1000 B** 的整型 token ID（缩小两万倍以上）。SenseVoice 10 s 桶端到端真板耗时从 493.1 ms 降至 **239.6 ms**（-51.4%），5 s 桶降至 **119.7 ms**（RTF 0.037）。

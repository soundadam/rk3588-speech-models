"""将 FireRedASR2-CTC（sherpa-onnx int8 ONNX）转为 RK3588 FP16 RKNN 定长桶与 sidecar。

在 x86-64 Linux 的 rknn-toolkit2（2.5.0）环境里运行，依赖 ``onnx``、``numpy``、``rknn-toolkit2``。

图改写要点（v3 allfuse，Orange Pi 5 Plus / RK3588 / librknnrt 2.5.0 实板验证）：

1. **反量化**：把 ``MatMulInteger`` / ``ConvInteger``（+ ``DynamicQuantizeLinear``）还原为
   纯 FP32 ``MatMul`` / ``Conv``（RK3588 不支持 ``w8a16``，``w8a8`` 会令 Conformer CER 崩至 100%）。
2. **FP16 数值安全重缩放**：基于 2 的幂次精确等价缩放（``LN(s*x) == LN(x)``），覆盖全部 16 层
   128 处 LayerNorm 与深度卷积、简化 32 处 FFN 半步残差、并在 Q/K/pos_bias 处预乘 ``1/sqrt(64)``，
   彻底消除 RK3588 FP16 ``exNorm`` 方差溢出与注意力峰值溢出。
3. **4D NCHW ``Conv1x1`` FFN & CTC + 专用 NEON ``ArgMax(axis=1)``**：将全部 32 组 FFN
   ``MatMul+Add`` 及尾端 ``ctc_lo``（1280→8667）改写为原生 4D NCHW ``Conv1x1``，尾端接
   ``ArgMax(axis=1)`` 直接命中 librknnrt 的 ``NC1HWC2 axis=1`` NEON 向量化路径。
4. **修复 RK3588 硬件 ``exSwish`` LUT 负半轴截断 Bug（无编译规则禁用）**：RK3588 融合后的
   ``exSwish`` 查找表在 ``x < -5.81`` 时被截断为常数 ``-0.01747``；FireRed 5120 维 FFN 中 >90%
   激活落在 ``[-35, -6]``，逐层叠加使实板 CER 从 17.13% 劣化至 29.66%。
   本脚本在 4D NCHW 域对 32 处 FFN ``Swish(x)`` 乘以纯 NPU 分段线性尾部门控
   ``Clip(0.5 * x + 3.9, 0.0, 1.0)``（``x >= -5.8`` 恒为 1，``x <= -7.8`` 恒为 0）。
   因 FFN 已在 4D NCHW 域且无需禁用 ``rknn-toolkit2`` 任何图融合规则，彻底消除了 v2 禁用
   mesh 规则引入的 +241 个冗余 Transpose 与 +160–205 ms 延迟回退，且 0 CPU fallback。

实板评测（AliMeeting 115 句 / 657.7 s，Orange Pi 5 Plus / RK3588）：
- 5 s 桶单核 Core 2：均值 `724.5 ms`（vs 旧 `swishfix` `884.5 ms`，-18%），三核 Core 012：均值
  `626.8 ms`（vs 旧 `swishfix` `832.2 ms`，-25%，RTF `0.1947`）；5 s + 10 s 路由保持无损 CER。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

SIDECAR_FORMAT = "wmic-model-sidecar.v1"
SAMPLE_RATE = 16000
SWISH_GATE_SLOPE = 0.5
SWISH_GATE_BIAS = 3.9
#: 写进 sidecar 的 source.variant，也定输出文件名（firered_v3_5s_allfuse.rknn）
VARIANT = "v3_allfuse"

# 2 的幂次精确等价缩放系数（消除 RK3588 FP16 exNorm 方差溢出）
S_IN = [1 / 2] + [1 / 4] * 15
S_MID = [1 / 4] * 15 + [1 / 32]
S_POST = [1 / 4] * 14 + [1 / 64, 1 / 32]
BETA_DW = [
    1 / 2,
    1 / 2,
    1 / 4,
    1 / 4,
    1 / 4,
    1 / 8,
    1 / 8,
    1 / 8,
    1 / 8,
    1 / 32,
    1 / 16,
    1 / 16,
    1 / 4,
    1 / 4,
    1 / 4,
    1 / 4,
]


def _const_map(g: onnx.GraphProto) -> dict[str, np.ndarray]:
    consts: dict[str, np.ndarray] = {}
    for init in g.initializer:
        consts[init.name] = numpy_helper.to_array(init)
    for n in g.node:
        if n.op_type == "Constant":
            for a in n.attribute:
                if a.name == "value":
                    consts[n.output[0]] = numpy_helper.to_array(a.t)
    return consts


def dequantize_graph(model: onnx.ModelProto) -> onnx.ModelProto:
    """将 DynamicQuantizeLinear + MatMulInteger/ConvInteger 还原为 FP32 MatMul/Conv。"""
    g = model.graph
    consts = _const_map(g)
    by_out = {o: n for n in g.node for o in n.output}
    by_in: dict[str, list[onnx.NodeProto]] = {}
    for n in g.node:
        for i in n.input:
            by_in.setdefault(i, []).append(n)

    remove_nodes: set[int] = set()
    node_idx = {id(n): idx for idx, n in enumerate(g.node)}
    repl_map: dict[int, onnx.NodeProto] = {}
    new_inits: list[onnx.TensorProto] = []
    replaced_mm = replaced_conv = 0

    for idx, n in enumerate(g.node):
        if n.op_type not in ("MatMulInteger", "ConvInteger"):
            continue
        x_q, w_q_name = n.input[0], n.input[1]
        w_zp_name = n.input[3] if len(n.input) > 3 else None

        dql = by_out.get(x_q)
        assert dql is not None and dql.op_type == "DynamicQuantizeLinear", (n.name, dql)
        x_fp32 = dql.input[0]
        x_scale_name = dql.output[1]

        cast_list = by_in.get(n.output[0], [])
        assert len(cast_list) == 1 and cast_list[0].op_type == "Cast", (n.name, cast_list)
        cast_n = cast_list[0]

        mul_list = by_in.get(cast_n.output[0], [])
        assert len(mul_list) == 1 and mul_list[0].op_type == "Mul", (n.name, mul_list)
        mul_n = mul_list[0]

        scale_in = mul_n.input[1] if mul_n.input[0] == cast_n.output[0] else mul_n.input[0]
        scale_node = by_out.get(scale_in)
        scale_nodes_to_remove = []
        if scale_node is not None and scale_node.op_type == "Reshape":
            scale_nodes_to_remove.append(scale_node)
            scale_node = by_out.get(scale_node.input[0])
        assert scale_node is not None and scale_node.op_type == "Mul", (n.name, scale_node)
        scale_nodes_to_remove.append(scale_node)
        w_scale_name = (
            scale_node.input[1] if scale_node.input[0] == x_scale_name else scale_node.input[0]
        )

        w_q = consts[w_q_name]
        w_scale = consts[w_scale_name]
        w_zp = consts.get(w_zp_name) if w_zp_name else None

        w_f = w_q.astype(np.float32)
        if w_zp is not None:
            zp_f = w_zp.astype(np.float32)
            if zp_f.ndim == 1 and w_f.ndim == 4:
                zp_f = zp_f.reshape((-1, 1, 1, 1))
            elif zp_f.ndim == 1 and w_f.ndim == 3:
                zp_f = zp_f.reshape((-1, 1, 1))
            w_f = w_f - zp_f
        sc_f = w_scale.astype(np.float32)
        if sc_f.ndim == 1 and w_f.ndim == 4:
            sc_f = sc_f.reshape((-1, 1, 1, 1))
        elif sc_f.ndim == 1 and w_f.ndim == 3:
            sc_f = sc_f.reshape((-1, 1, 1))
        w_f = (w_f * sc_f).astype(np.float32)

        w_new_name = w_q_name + "_fp32"
        new_inits.append(numpy_helper.from_array(w_f, name=w_new_name))

        if n.op_type == "MatMulInteger":
            new_n = helper.make_node(
                "MatMul", [x_fp32, w_new_name], [mul_n.output[0]], name=n.name + "_fp32"
            )
            replaced_mm += 1
        else:
            attrs = {
                a.name: helper.get_attribute_value(a)
                for a in n.attribute
                if a.name in ("dilations", "group", "kernel_shape", "pads", "strides", "auto_pad")
            }
            new_n = helper.make_node(
                "Conv", [x_fp32, w_new_name], [mul_n.output[0]], name=n.name + "_fp32", **attrs
            )
            replaced_conv += 1

        remove_nodes.add(idx)
        remove_nodes.add(node_idx[id(cast_n)])
        remove_nodes.add(node_idx[id(mul_n)])
        for sn in scale_nodes_to_remove:
            if len(by_in.get(sn.output[0], [])) <= 1:
                remove_nodes.add(node_idx[id(sn)])
        repl_map[idx] = new_n

    ordered = [
        repl_map.get(idx, n)
        for idx, n in enumerate(g.node)
        if idx in repl_map or idx not in remove_nodes
    ]
    del g.node[:]
    g.node.extend(ordered)
    g.initializer.extend(new_inits)
    print(f"Dequantized {replaced_mm} MatMul + {replaced_conv} Conv -> FP32.")
    return model


def _rewire(g: onnx.GraphProto, old: str, new: str) -> None:
    for n in g.node:
        for j, inp in enumerate(n.input):
            if inp == old:
                n.input[j] = new
    for o in g.output:
        if o.name == old:
            o.name = new


def strip_dead_masks(g: onnx.GraphProto) -> int:
    """``x_lens == seq_len`` 时所有 64 个 Conformer 掩码 ``Where`` 条件恒假，直接旁路。"""
    to_remove = []
    for n in g.node:
        if n.op_type == "Where" and "layer_stack." in n.name:
            _rewire(g, n.output[0], n.input[2])
            to_remove.append(n)
    for n in to_remove:
        g.node.remove(n)
    return len(to_remove)


def apply_fp16_safe_scaling(g: onnx.GraphProto) -> None:
    """对 16 层 Conformer 执行 2 的幂次精确等价缩放、FFN 半步残差简化与 MHSA 预缩放。"""
    nodes_by_name = {n.name: n for n in g.node}
    inits_by_name = {i.name: i for i in g.initializer}

    def scale_init(name: str, factor: float) -> None:
        init = inits_by_name[name]
        arr = numpy_helper.to_array(init).astype(np.float32) * factor
        init.CopyFrom(numpy_helper.from_array(arr.astype(np.float32), name=name))

    def scale_node_weight(node_name: str, factor: float) -> None:
        scale_init(nodes_by_name[node_name].input[1], factor)

    def set_const_node(node_name: str, val: float) -> None:
        node = nodes_by_name[node_name]
        for a in node.attribute:
            if a.name == "value":
                arr = numpy_helper.to_array(a.t)
                a.t.CopyFrom(numpy_helper.from_array(np.full(arr.shape, val, dtype=np.float32)))
                return
        raise AssertionError(f"No value attr in {node_name}")

    scale_node_weight("/encoder/input_preprocessor/out/MatMul_quant_fp32", S_IN[0])
    scale_init("encoder.input_preprocessor.out.bias", S_IN[0])

    for i in range(16):
        p = f"/encoder/layer_stack.{i}"
        s_in, s_mid, s_post, beta = S_IN[i], S_MID[i], S_POST[i], BETA_DW[i]

        # FFN1: x1 = s_mid * (x_orig + 0.5 * ffn1_out_orig)
        scale_node_weight(f"{p}/ffn1/net/net.4/MatMul_quant_fp32", 0.5 * s_mid)
        scale_init(f"encoder.layer_stack.{i}.ffn1.net.4.bias", 0.5 * s_mid)
        add1 = nodes_by_name[f"{p}/Add"]
        mul0 = nodes_by_name[f"{p}/Mul"]
        ffn1_lin_out = f"{p}/ffn1/net/net.4/Add_output_0"
        skip1 = s_mid / s_in
        if abs(skip1 - 1.0) < 1e-9:
            add1.input[0], add1.input[1] = mul0.input[0], ffn1_lin_out
        else:
            set_const_node(f"{p}/Constant", skip1)
            add1.input[0], add1.input[1] = mul0.output[0], ffn1_lin_out

        # MHSA 预缩放（0.25 on Q/pos_bias, 0.5 on K/linear_pos -> 0.125 = 1/sqrt(64)）
        scale_node_weight(f"{p}/mhsa/w_qs/MatMul_quant_fp32", 0.25)
        scale_init(f"encoder.layer_stack.{i}.mhsa.pos_bias_u", 0.25)
        scale_init(f"encoder.layer_stack.{i}.mhsa.pos_bias_v", 0.25)
        scale_node_weight(f"{p}/mhsa/w_ks/MatMul_quant_fp32", 0.5)
        scale_node_weight(f"{p}/mhsa/linear_pos/MatMul_quant_fp32", 0.5)
        mhsa_mul = nodes_by_name[f"{p}/mhsa/Mul"]
        _rewire(g, mhsa_mul.output[0], mhsa_mul.input[0])

        scale_node_weight(f"{p}/mhsa/fc/MatMul_quant_fp32", s_mid)
        scale_node_weight(f"{p}/conv/depthwise_conv/Conv_quant_fp32", beta)
        scale_node_weight(f"{p}/conv/pointwise_conv2/Conv_quant_fp32", s_mid)

        # FFN2: x4 = s_post * (x3_orig + 0.5 * ffn2_out_orig)
        scale_node_weight(f"{p}/ffn2/net/net.4/MatMul_quant_fp32", 0.5 * s_post)
        scale_init(f"encoder.layer_stack.{i}.ffn2.net.4.bias", 0.5 * s_post)
        add2 = nodes_by_name[f"{p}/Add_1"]
        mul2 = nodes_by_name[f"{p}/Mul_2"]
        ffn2_lin_out = f"{p}/ffn2/net/net.4/Add_output_0"
        skip2 = s_post / s_mid
        if abs(skip2 - 1.0) < 1e-9:
            add2.input[0], add2.input[1] = mul2.input[0], ffn2_lin_out
        else:
            set_const_node(f"{p}/Constant_2", skip2)
            add2.input[0], add2.input[1] = mul2.output[0], ffn2_lin_out

        if i < 15:
            scale_init(f"encoder.layer_stack.{i}.layer_norm.weight", S_IN[i + 1])
            scale_init(f"encoder.layer_stack.{i}.layer_norm.bias", S_IN[i + 1])


def rewrite_ffn_and_ctc_to_conv1x1(g: onnx.GraphProto) -> None:
    """将 32 组 FFN MatMul+Add 与尾端 ctc_lo+ArgMax 改写为原生 4D NCHW Conv1x1 + ArgMax(axis=1)。"""
    inits = {i.name: numpy_helper.to_array(i) for i in g.initializer}
    nodes_by_name = {n.name: n for n in g.node}
    extra_inits: list[onnx.TensorProto] = []

    def make_conv1x1(
        name_base: str, x_4d: str, w_2d_name: str, b_1d_name: str | None, out_4d: str
    ) -> onnx.NodeProto:
        w = inits[w_2d_name]
        w4 = np.ascontiguousarray(w.T[:, :, None, None], dtype=np.float32)
        wn = name_base + "_w4d"
        extra_inits.append(numpy_helper.from_array(w4, name=wn))
        inputs = [x_4d, wn] + ([b_1d_name] if b_1d_name is not None else [])
        return helper.make_node(
            "Conv",
            inputs,
            [out_4d],
            name=name_base + "_conv1x1",
            kernel_shape=[1, 1],
            strides=[1, 1],
            pads=[0, 0, 0, 0],
        )

    unsq_ax = "v3_unsq_ax2"
    sq1_ax = "v3_sq_ax1"
    extra_inits.append(numpy_helper.from_array(np.array([2], dtype=np.int64), name=unsq_ax))
    extra_inits.append(numpy_helper.from_array(np.array([1], dtype=np.int64), name=sq1_ax))

    ffn_specs: dict[int, tuple] = {}
    for i in range(16):
        for ffn in ("ffn1", "ffn2"):
            p = f"/encoder/layer_stack.{i}/{ffn}/net"
            mm1 = nodes_by_name[f"{p}/net.1/MatMul_quant_fp32"]
            add1 = nodes_by_name[f"{p}/net.1/Add"]
            mm2 = nodes_by_name[f"{p}/net.4/MatMul_quant_fp32"]
            add2 = nodes_by_name[f"{p}/net.4/Add"]
            b1 = add1.input[0] if add1.input[1] == mm1.output[0] else add1.input[1]
            b2 = add2.input[0] if add2.input[1] == mm2.output[0] else add2.input[1]
            ffn_specs[id(mm1)] = ("mm1", f"v3_l{i}_{ffn}", mm1, add1, b1)
            ffn_specs[id(add1)] = ("skip",)
            ffn_specs[id(mm2)] = ("mm2", f"v3_l{i}_{ffn}", mm2, add2, b2)
            ffn_specs[id(add2)] = ("skip",)

    ctc_mm = nodes_by_name["/ctc/ctc_lo/MatMul_quant_fp32"]
    ctc_add = nodes_by_name["/ctc/ctc_lo/Add"]
    ctc_am = nodes_by_name["ctc_argmax"]
    ctc_b = ctc_add.input[0] if ctc_add.input[1] == ctc_mm.output[0] else ctc_add.input[1]

    new_nodes: list[onnx.NodeProto] = []
    for n in g.node:
        nid = id(n)
        if nid in ffn_specs:
            spec = ffn_specs[nid]
            if spec[0] == "skip":
                continue
            if spec[0] == "mm1":
                _, base, mm1, add1, b1 = spec
                t_out, u_out = base + "_in_tp", base + "_in_4d"
                new_nodes.append(
                    helper.make_node(
                        "Transpose", [mm1.input[0]], [t_out], name=t_out, perm=[0, 2, 1]
                    )
                )
                new_nodes.append(
                    helper.make_node("Unsqueeze", [t_out, unsq_ax], [u_out], name=base + "_in_unsq")
                )
                new_nodes.append(
                    make_conv1x1(base + "_up", u_out, mm1.input[1], b1, add1.output[0])
                )
            elif spec[0] == "mm2":
                _, base, mm2, add2, b2 = spec
                c_out, s_out = base + "_dn_4d", base + "_dn_3d"
                new_nodes.append(make_conv1x1(base + "_dn", mm2.input[0], mm2.input[1], b2, c_out))
                new_nodes.append(
                    helper.make_node("Squeeze", [c_out, unsq_ax], [s_out], name=base + "_out_sq")
                )
                new_nodes.append(
                    helper.make_node(
                        "Transpose",
                        [s_out],
                        [add2.output[0]],
                        name=base + "_out_tp",
                        perm=[0, 2, 1],
                    )
                )
            continue
        if nid == id(ctc_mm):
            t_out, u_out = "v3_ctc_in_tp", "v3_ctc_in_4d"
            l_out, am_out = "v3_ctc_logits_4d", "v3_ctc_am_3d"
            new_nodes.append(
                helper.make_node(
                    "Transpose", [ctc_mm.input[0]], [t_out], name=t_out, perm=[0, 2, 1]
                )
            )
            new_nodes.append(
                helper.make_node("Unsqueeze", [t_out, unsq_ax], [u_out], name="v3_ctc_in_unsq")
            )
            new_nodes.append(make_conv1x1("v3_ctc", u_out, ctc_mm.input[1], ctc_b, l_out))
            new_nodes.append(
                helper.make_node(
                    "ArgMax", [l_out], [am_out], name="v3_ctc_argmax", axis=1, keepdims=0
                )
            )
            new_nodes.append(
                helper.make_node("Squeeze", [am_out, sq1_ax], ["token_ids"], name="v3_ctc_sq")
            )
            continue
        if nid in (id(ctc_add), id(ctc_am)):
            continue
        new_nodes.append(n)

    del g.node[:]
    g.node.extend(new_nodes)
    g.initializer.extend(extra_inits)


def apply_swish_tail_gate(
    g: onnx.GraphProto, slope: float = SWISH_GATE_SLOPE, bias: float = SWISH_GATE_BIAS
) -> int:
    """对 32 处 FFN 4D NCHW ``Mul(x, Sigmoid(x))`` 乘以 ``Clip(slope * x + bias, 0, 1)``，
    消除 RK3588 exSwish 在 ``x < -5.81`` 的硬件 LUT 截断，同时保持全部 RKNN 融合规则开启。"""
    by_out = {o: n for n in g.node for o in n.output}
    new_nodes: list[onnx.NodeProto] = []
    fixed = 0
    for n in g.node:
        if n.op_type == "Mul" and len(n.input) == 2 and ("/ffn1/" in n.name or "/ffn2/" in n.name):
            a, b = n.input
            pa, pb = by_out.get(a), by_out.get(b)
            x_name = None
            if pb is not None and pb.op_type == "Sigmoid" and pb.input[0] == a:
                x_name = a
            elif pa is not None and pa.op_type == "Sigmoid" and pa.input[0] == b:
                x_name = b
            if x_name is not None:
                orig_out = n.output[0]
                raw_swish = orig_out + "_raw_swish"
                n.output[0] = raw_swish
                new_nodes.append(n)
                base = f"{n.name}_tgate"
                cs, cb, cz, co = base + "_c_s", base + "_c_b", base + "_c_0", base + "_c_1"
                g.initializer.extend(
                    [
                        numpy_helper.from_array(np.array([slope], np.float32), name=cs),
                        numpy_helper.from_array(np.array([bias], np.float32), name=cb),
                        numpy_helper.from_array(np.array(0.0, np.float32), name=cz),
                        numpy_helper.from_array(np.array(1.0, np.float32), name=co),
                    ]
                )
                new_nodes.extend(
                    [
                        helper.make_node("Mul", [x_name, cs], [base + "_mul"], name=base + "_mul"),
                        helper.make_node(
                            "Add", [base + "_mul", cb], [base + "_add"], name=base + "_add"
                        ),
                        helper.make_node(
                            "Clip", [base + "_add", cz, co], [base + "_clip"], name=base + "_clip"
                        ),
                        helper.make_node(
                            "Mul", [raw_swish, base + "_clip"], [orig_out], name=base + "_apply"
                        ),
                    ]
                )
                fixed += 1
                continue
        new_nodes.append(n)
    del g.node[:]
    g.node.extend(new_nodes)
    return fixed


def prune_dead(g: onnx.GraphProto) -> None:
    """反向 BFS 清除未连接到输出的死节点与常量。"""
    by_out = {o: n for n in g.node for o in n.output}
    need_t = {o.name for o in g.output}
    need_n: set[int] = set()
    stack = list(need_t)
    while stack:
        t = stack.pop()
        nd = by_out.get(t)
        if nd is not None and id(nd) not in need_n:
            need_n.add(id(nd))
            for inp in nd.input:
                if inp and inp not in need_t:
                    need_t.add(inp)
                    stack.append(inp)
    kept_nodes = [n for n in g.node if id(n) in need_n]
    kept_inits = [i for i in g.initializer if i.name in need_t]
    del g.node[:]
    g.node.extend(kept_nodes)
    del g.initializer[:]
    g.initializer.extend(kept_inits)


def build_static_onnx(src: Path, dst: Path, frames: int) -> None:
    m = onnx.load(str(src))
    m = dequantize_graph(m)
    g = m.graph

    for inp in g.input:
        if inp.name == "x":
            dims = inp.type.tensor_type.shape.dim
            dims[0].dim_value = 1
            dims[1].dim_value = frames
            dims[2].dim_value = 80
    kept_inputs = [i for i in g.input if i.name != "x_lens"]
    del g.input[:]
    g.input.extend(kept_inputs)
    g.initializer.append(numpy_helper.from_array(np.array([frames], np.int64), name="x_lens"))

    del g.output[:]
    log_sm = [n for n in g.node if n.op_type == "LogSoftmax" and n.output[0] == "log_probs"]
    if log_sm:
        logits_name = log_sm[0].input[0]
        g.node.remove(log_sm[0])
    else:
        logits_name = "log_probs"
    g.node.append(
        helper.make_node(
            "ArgMax", [logits_name], ["token_ids"], name="ctc_argmax", axis=-1, keepdims=0
        )
    )
    g.output.append(helper.make_tensor_value_info("token_ids", TensorProto.INT64, [1, frames // 4]))

    n_where = strip_dead_masks(g)
    apply_fp16_safe_scaling(g)
    rewrite_ffn_and_ctc_to_conv1x1(g)
    n_swish = apply_swish_tail_gate(g)
    del g.value_info[:]
    prune_dead(g)
    print(
        f"Stripped {n_where} dead Where ops, applied FP16-safe scaling + 4D Conv1x1 FFN/CTC, "
        f"gated {n_swish} FFN Swish ops. Final nodes: {len(g.node)}"
    )

    dst.parent.mkdir(parents=True, exist_ok=True)
    data_path = dst.parent / (dst.name + ".data")
    if data_path.exists():
        data_path.unlink()
    onnx.save_model(
        m,
        str(dst),
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location=dst.name + ".data",
        size_threshold=1024,
    )


def compile_rknn(onnx_path: Path, rknn_path: Path, *, target: str = "rk3588") -> None:
    from rknn.api import RKNN

    t0 = time.perf_counter()
    r = RKNN(verbose=False)
    assert (
        r.config(
            target_platform=target,
            optimization_level=3,
            float_dtype="float16",
            compress_weight=True,
            enable_flash_attention=False,
        )
        == 0
    )
    assert r.load_onnx(model=str(onnx_path)) == 0
    assert r.build(do_quantization=False) == 0
    rknn_path.parent.mkdir(parents=True, exist_ok=True)
    assert r.export_rknn(str(rknn_path)) == 0
    r.release()
    mb = rknn_path.stat().st_size / (1024 * 1024)
    print(f"Exported {rknn_path} ({mb:.1f} MB) in {time.perf_counter() - t0:.1f}s")


def write_sidecar(
    path: Path,
    *,
    model_id: str,
    version: str,
    rknn_name: str,
    frames: int,
) -> None:
    doc = {
        "format": SIDECAR_FORMAT,
        "model_id": model_id,
        "version": version,
        "files": {"rknn": rknn_name},
        "inputs": [{"name": "x", "shape": [1, frames, 80], "dtype": "float32"}],
        "outputs": [{"name": "token_ids", "shape": [1, frames // 4], "dtype": "float32"}],
        "frames": frames,
        "sample_rate": SAMPLE_RATE,
        "params": {"family": "fire_red_ctc", "tokens": "tokens.txt", "cmvn": "cmvn.json"},
        "source": {
            "script": "export/rknn/firered_ctc.py",
            "float_dtype": "float16",
            "compress_weight": True,
            "swish_tail_gate": {"slope": SWISH_GATE_SLOPE, "bias": SWISH_GATE_BIAS},
            "toolkit": "rknn-toolkit2==2.5.0",
            "variant": VARIANT,
        },
    }
    path.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description="Export FireRedASR2-CTC static FP16 RKNN buckets.")
    ap.add_argument("--src", type=Path, required=True, help="sherpa-onnx FireRed model.int8.onnx")
    ap.add_argument(
        "--out-dir", type=Path, required=True, help="output directory for .rknn & sidecars"
    )
    ap.add_argument("--frames", type=int, nargs="+", default=[500, 1000])
    ap.add_argument("--version", default="2026-02-25")
    ap.add_argument("--primary-stem", default="sherpa-onnx-fire-red-asr2-ctc-zh_en-int8-2026-02-25")
    ap.add_argument("--target", default="rk3588")
    ap.add_argument("--onnx-only", action="store_true")
    args = ap.parse_args()

    for idx, frames in enumerate(sorted(args.frames)):
        secs = frames // 100
        onnx_path = args.out_dir / f"firered_{VARIANT[:2]}_{secs}s_{VARIANT[3:]}.onnx"
        rknn_name = f"firered_{VARIANT[:2]}_{secs}s_{VARIANT[3:]}.rknn"
        rknn_path = args.out_dir / rknn_name
        build_static_onnx(args.src, onnx_path, frames)
        if not args.onnx_only:
            compile_rknn(onnx_path, rknn_path, target=args.target)
            model_id = args.primary_stem if idx == 0 else f"firered-asr2-ctc-{secs}s"
            side_path = args.out_dir / f"{model_id}.model.json"
            write_sidecar(
                side_path,
                model_id=model_id,
                version=args.version,
                rknn_name=rknn_name,
                frames=frames,
            )
            print(f"  {rknn_name}: sha256={_sha256(rknn_path)} bytes={rknn_path.stat().st_size}")
            print(
                f"  {side_path.name}: sha256={_sha256(side_path)} bytes={side_path.stat().st_size}"
            )


if __name__ == "__main__":
    main()

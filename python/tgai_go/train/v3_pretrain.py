# -*- coding: utf-8 -*-
"""V3 **真实预训练**入口：真语料 + LR 调度 + 梯度裁剪 + checkpoint / 续训。

`tgai_go.train.v3_train_cli` 只能跑"随机 ids 冒烟"（无数据、无调度、无存档）。
本文件补上**真正能拿去预训练**的那一层，模型与前向完全复用 `v3_train_cli`
（`build` / `params_of` / `layer_kinds`），**不复制第二份模型实现**：

    python -m tgai_go.train.v3_pretrain \\
        --data D:\\TGAI-V3-1.5B\\01_corpus\\packed512\\s512 \\
        --d 256 --layers 4 --E 2 --seq 256 --vocab 96000 \\
        --steps 60 --warmup-steps 5 --out D:\\orv_runs\\v3p_small

## 数据：照 `data_v3.py` / `train_v3.py` 的语义，不自己发明

真 V3 训练用的打包产物是 `part-XXXXX.npz`，每个分片三个数组（实测
`D:\\TGAI-V3-1.5B\\01_corpus\\packed512\\s512\\part-00000.npz`：`(4001, 512)`）：

| 键 | dtype | 语义 |
| --- | --- | --- |
| `input_ids` | int32 `(N, T)` | 打包后的 token 序列（多篇文档首尾相接 + `<pad>` 补齐）|
| `labels` | int32 `(N, T)` | `labels[t] == input_ids[t]`（实测 98.6~99.2%）；文档首 token 与 pad 位 = `-100` |
| `seg_id` | int16 `(N, T)` | 每个 token 的文档号，`<0` = padding |

三条关键语义（都是"写错了不报错、loss 照样降"的那种）：

1. **shift 在模型里**：`loss = CE(logits[:, :-1], labels[:, 1:], ignore_index=-100)`
   （`model_v3.py:1508-1515`）。`labels[t] == ids[t]` 不是"抄输入"，因为错了一位。
2. **块对角掩码**：`seg_id` → `mask[i,j] = (j<=i) & (seg[j]==seg[i]) & (seg[i]>=0)`，
   跨文档**互不可见**（`data_v3.make_seg_mask` / `v3_masks.make_seg_mask`）。
   只做因果不做块对角会让文档互相泄漏，**训练不报错**（参考实现记录的 P0）。
3. **CSA 也要 seg**：压缩池化按文档边界切 chunk（`v3_csa.make_plan(..., seg=...)`），
   否则会把两篇文档的 token 池进同一个 chunk。

`input_ids >= vocab` 会静默算错 embedding，所以**每个窗口**都做一次 `max(id) < vocab`
校验（成本可忽略）；开训前还会先扫第一个分片的头部，早失败。

## 数据位置与续训

分片级 + 分片内双重打乱（照 `train_v3.py::PackedDataset.order` 的做法），
种子只由 `(seed, epoch, 物理分片号)` 决定 ⇒ **只存 4 个整数**（epoch / rank / offset /
consumed）就能精确回到断点。为什么不走"全局 300 万位置 permutation"：那样每步跳到随机
分片，读盘是随机的（`train_v3.py` 实测 0.985 s/步、占总时间 76%）。

## checkpoint：为什么不用 `ckpt.save_checkpoint`

`tgai_go.train.ckpt` 的 `save_checkpoint` / `load_checkpoint` 是**为 V2.7 训练器写死的**：

* `ckpt.iter_named_tensors(tr, st, names)` 按 `.TG` 张量名分派，依赖 `tr.layers[i]["attn"]["q"]`
  这种"分头后的模块列表"结构 —— V3 的参数是**扁平张量 dict**（`build()` 的产物），没有这层；
* `save_checkpoint` 开头 `read_tok_blob(src_tg)` **必须有带分词段的源 `.TG`**；V3 从零预训练
  时没有这个文件；
* 它把权重写 **TG4 / bf16**（`write_tg4_stream(..., weight_dtype=DT_BF16)`）⇒ 续训会损失精度，
  无法做到"续训后 loss 与不中断一致"。

所以本文件**复用** `ckpt` 里与 V2.7 无关的部分（`checkpoint_dir` / `list_checkpoints` /
`rotate` / `CKPT_META` 约定），权重与优化器状态按 **fp32 逐张量 `.npy`** 落盘：
`to_numpy()` → `np.save` → `copy_h2d_into(buf)` 原样写回**已有设备缓冲**（不新分配，
续训峰值显存与正常训练相同）。参数名逐个校验，cfg / seed / LR 计划不匹配直接报错。

## 续训一致性（本文件的验收点）

`--steps` 是 LR 余弦的 **horizon**（`T_max = steps - warmup`），`--stop-at` 才是"跑到第几步停"。
所以"制造中断"的写法是 `--steps 60 --stop-at 30`，续训仍用 `--steps 60` ——
两条曲线共用同一套 LR 计划，差异只可能来自"状态没恢复干净"。
checkpoint 里存了 `step / 调度器状态 / AdamW.t / m / v / 数据位置`，**缺一项都会漂移**。

## 与 `v3_train_cli` 的关系

* 不修改 `v3_train_cli`；`build` / `params_of` / `layer_kinds` 直接 import 复用；
* 前向多了两样东西：`seg`（块对角掩码 + CSA 分段）与 **shift 后的 ignore_index CE**；
* 少了一样东西（**已知差距**）：参考实现的 MoE 辅助损失（balance + router z-loss）
  与 QK-Clip 未实现 —— 本文件只做"主干 + 数据 + 调度 + 存档"，
  长跑前需要单独补 aux loss，否则 MoE 可能塌缩。

## 已知限制

* **只支持单卡**（ORV 现状）；`--batch > 1` 只是把 B 条序列并成一批，不是数据并行。
* **`.bin` 必须显式 `--bin-dtype`**（uint16/uint32）：猜错 dtype 不会报错，只会把 token 读成垃圾。
* `--seq` 小于分片宽度时按连续窗口切（512 → 2×256）；窗口首 token 丢了上文，
  属于"裁窗"而不是"重新打包"，跨文档隔离仍由 `seg_id` 保证。
* 续训必须有 `--out`（checkpoint 写到 `--out/step_%06d`）。
"""
from __future__ import annotations

import argparse
import ast
import glob
import json
import math
import os
import struct
import subprocess
import tempfile
import threading
import time
import zipfile

import numpy as np

# 每步是否做一次全局同步（只为 dt 计时与日志实时；关掉可量真实吞吐）。
# 见 docs/HOSTHOTSPOTS_2026-11-23.md：V100 上单次 sync ≈ 11 ms，每步 1 次。
_STEP_SYNC = os.environ.get("TG_STEP_SYNC", "1") != "0"

from tgai_go import train as T
from tgai_go.train import ckpt
from tgai_go.train import moe_balance as MB
from tgai_go.train import qk_clip as QKC
from tgai_go.train import v3_moe as MOE
from tgai_go.train import v3_ops as V
from tgai_go.train import v3_masks as MK
from tgai_go.train import v3_train_cli as CLI
from tgai_go.train import optim_muon as OM
from tgai_go.train import observability as OBS

__all__ = ["PackedCorpus", "build_arg_parser", "main",
           "param_slots", "save_params", "load_params",
           "save_optimizer", "load_optimizer", "forward_loss",
           "save_run", "resolve_resume"]

SCHEMA = 1                     # checkpoint 格式版本（改字段必须 +1）
NPY_MAGIC = b"\x93NUMPY"
IGNORE_INDEX = -100            # 与 data_v3 / model_v3 的忽略值一致


def _aux_coefs(cfg=None):
    """读 MoE 辅助项系数：`(z_loss 系数, aux_bal 系数)`。

    优先级：cfg 的 `moe_router_z_loss` / `moe_aux_alpha`（与 PyTorch 参考同名）
    → 环境变量 `ORV_Z_LOSS` / `ORV_AUX_BAL`（旧接口，兼容）→ 默认 0。
    默认 0 ⇒ `forward_loss` 里那段**完全跳过**；非法值抛 ValueError（不静默当 0）。
    """
    return (MB.resolve_coef(cfg, "moe_router_z_loss", "ORV_Z_LOSS", 0.0),
            MB.resolve_coef(cfg, "moe_aux_alpha", "ORV_AUX_BAL", 0.0))


def _qk_clip_entries(P, cfg):
    """V3 flat 参数 → QK-Clip 通用 entries（Global: wq/wk；CSA: csa["wq"]/csa["wk"]）。"""
    d_k = int(cfg["d"]) // int(cfg["n_q"])
    entries = []
    for L in P["layers"]:
        cw = L.get("csa")
        if cw is not None:
            q, k = cw["wq"], cw.get("wk")
        else:
            q, k = L["wq"], L["wk"]
        nq = int(q.shape[0]) // d_k
        nk = (int(k.shape[0]) // d_k) if k is not None else 0
        entries.append({"q": q, "k": k, "n_q": nq, "n_kv": nk, "d_k": d_k})
    return entries


def _named_params_pyt(P):
    """ORV 参数树 → PyTorch 风格命名 [(name, tensor)]（按 id 去重，tie 只保留 embed.weight）。

    命名用于 `optim_muon.split_params_for_muon` 的名称规则路由；所有 ORV 参数都必须
    被覆盖（调用方会核对 id 集合 == `CLI.params_of(P)`）。
    """
    out = []
    seen = set()

    def add(name, t):
        if t is None:
            return
        k = id(t)
        if k in seen:
            return
        seen.add(k)
        out.append((name, t))

    add("embed.weight", P.get("emb"))
    add("norm.weight", P.get("ln_f"))
    add("lm_head.weight", P.get("head"))
    for i, L in enumerate(P.get("layers", []) or []):
        pre = "layers.%d." % i
        add(pre + "ln1.weight", L.get("ln1"))
        add(pre + "ln2.weight", L.get("ln2"))
        add(pre + "ffn.router.weight", L.get("router"))
        if "csa" in L:
            c = L["csa"]
            for k, nm in (("wq", "attn.q_proj.weight"),
                          ("wkv", "attn.kv_down.weight"),
                          ("wk", "attn.k_down.weight"),
                          ("wv", "attn.v_down.weight"),
                          ("wo", "attn.o_proj.weight"),
                          ("conv", "attn.csa_conv.weight"),
                          ("ln", "attn.csa_norm.weight"),
                          ("gate", "attn.csa_gate"),
                          ("qn", "attn.q_norm.weight"),
                          ("kn", "attn.k_norm.weight")):
                add(pre + nm, c.get(k))
        else:
            for k, nm in (("wq", "attn.q_proj.weight"),
                          ("wk", "attn.k_proj.weight"),
                          ("wv", "attn.v_proj.weight"),
                          ("wo", "attn.o_proj.weight"),
                          ("qn", "attn.q_norm.weight"),
                          ("kn", "attn.k_norm.weight")):
                add(pre + nm, L.get(k))
        for arr, pat in (("W1", "ffn.experts.%d.w1.weight"),
                         ("W2", "ffn.experts.%d.w2.weight"),
                         ("W3", "ffn.experts.%d.w3.weight")):
            for e, t in enumerate(L.get(arr, []) or []):
                add(pre + (pat % e), t)
        for k, nm in (("S1", "ffn.shared_experts.w1.weight"),
                      ("S2", "ffn.shared_experts.w2.weight"),
                      ("S3", "ffn.shared_experts.w3.weight")):
            add(pre + nm, L.get(k))
        add(pre + "ffn.post_norm.weight", L.get("post_norm"))
        for k, nm in (("res_w_attn", "attn_res.w_attn"),
                      ("res_gn_attn", "attn_res.gn_attn"),
                      ("res_w_mlp", "attn_res.w_mlp"),
                      ("res_gn_mlp", "attn_res.gn_mlp")):
            add(pre + nm, L.get(k))
    # 兜底：未来新增字段也必须进优化器（用 misc.* → AdamW），绝不静默漏参数
    for name, t in OM.named_params_from_tree(P):
        if id(t) not in seen:
            add("misc." + name, t)
    return out


# ═════════════════════════════════════════════════════════════════════════
# V3 预设（与 PyTorch `model_v3.preset(name)` 逐字段同源；V3 1.5B 生产配置）
# ═════════════════════════════════════════════════════════════════════════
PRESET_V3_1_5B = {
    "d": 1024, "layers": 16, "E": 16, "n_q": 16, "d_ff": 1664, "vocab": 96000,
    "top_k": 2, "csa": 4,
    "tie_embeddings": True, "moe_balance": "quantile", "pad_id": 256,
    "z_loss": 1e-4, "aux_alpha": 1e-4, "moe_bias_lr": 1e-3,
    "qk_clip_tau": 100.0, "qk_clip_alpha": 0.5, "qk_telemetry_every": 4,
    "attn_res": True, "attn_res_block": 2, "moe_post_norm": True, "qk_norm": True,
    "n_kv_heads": 1, "csa_compress": 4, "csa_latent": 256,
    "csa_local_window": 128, "sliding_window": 128,
    "rope_theta": 10000.0, "hetero_rope": True,
    "rope_theta_local": 10000.0, "rope_theta_global": 160000.0,
    "partial_rotary_local": 1.0, "partial_rotary_global": 0.25,
    "max_seq": 2048,
}
PRESETS = {"save_v3_1_5b": PRESET_V3_1_5B}


def _explicit_cli_dests(parser, argv):
    """Return dest names explicitly present in argv (so preset cannot override them)."""
    explicit = set()
    amap = {}
    for act in getattr(parser, "_actions", []):
        for opt in getattr(act, "option_strings", []):
            amap[opt] = act.dest
    for tok in (argv if argv is not None else []):
        if not isinstance(tok, str) or not tok.startswith("-"):
            continue
        key = tok.split("=", 1)[0]
        if key in amap:
            explicit.add(amap[key])
    return explicit


def apply_preset(a, name, explicit=None):
    """把预设字段写到 argparse 结果上（只改模型架构/配置；数据/优化器/步数仍由 CLI 控制）。"""
    key = str(name or "").strip().lower()
    if not key:
        return a
    if key not in PRESETS:
        raise SystemExit("未知 --preset %r（支持：%s）"
                         % (name, ", ".join(sorted(PRESETS))))
    for k, v in PRESETS[key].items():
        if explicit is not None and k in explicit:
            continue          # 显式 CLI 参数优先于 preset（如 --z-loss 0/--aux-alpha 0/--pad-id）
        setattr(a, k, v)
    return a


def _rope_pair_for(cfg, seq, is_global):
    d_k = int(cfg["d"]) // int(cfg["n_q"])
    if cfg.get("hetero_rope"):
        th = float(cfg["rope_theta_global"] if is_global else cfg["rope_theta_local"])
        pr = float(cfg["partial_rotary_global"] if is_global
                   else cfg["partial_rotary_local"])
    else:
        th = float(cfg.get("rope_theta",
                           500000.0 if int(cfg.get("csa", 0) or 0) > 0 else 10000.0))
        pr = float(cfg.get("rope_partial", 1.0))
    rd = V.rope_rot_dim(d_k, pr)
    cos, sin = V.rope_cos_sin(int(seq), rd, th)
    return T.tensor(cos), T.tensor(sin)


def make_rope_tables(cfg, seq):
    """按层类型给出 RoPE 表：{'local': (cos,sin), 'global': (cos,sin)}。

    PyT `rope_cfg(is_global)`：hetero_rope=True 时 global / local 两套 (θ,partial)；
    否则两者都用 cfg.rope_theta + partial=1.0（表完全相同）。
    """
    loc = _rope_pair_for(cfg, seq, False)
    if cfg.get("hetero_rope"):
        glob = _rope_pair_for(cfg, seq, True)
    else:
        glob = loc
    return {"local": loc, "global": glob}


# ═════════════════════════════════════════════════════════════════════════
# 小工具
# ═════════════════════════════════════════════════════════════════════════
def _dump_grad_norms(params, path, names=None):
    """把**每个参数**的梯度范数落成 JSON（诊断用，`TG_DP_DUMP_GRADS=<path>`）。

    为什么需要它：两条归约路径的**总** gnorm 差 10.3%（11.850 vs 10.741），
    但总范数看不出是哪几个参数错了。逐参数一比就能立刻区分：
    漏乘 `1/world`（所有参数同比例）、某个参数被重复加（个别参数显著偏大）、
    还是某个参数根本没被归约（个别参数≈本地值）。
    """
    rows = []
    for i, p in enumerate(params):
        g = getattr(p, "grad", None)
        if g is None:
            rows.append([i, int(p.numel()), None])
            continue
        try:
            # ★ 实测核对过的写法（2026-11-21，别再凭记忆写）：
            #   `Tensor` 有 `.sum()`，但**没有** `.mul()` / `.matmul()` 方法，顶层也没有 `T.mul`。
            #   逐元素乘是运算符 `a * b`；矩阵乘是 `a @ b` 或顶层 `T.matmul(a, b)`。
            #   （第一版我写 `g.mul(g).sum()`，看着像对的，实际每次都会抛
            #     AttributeError 然后**静默**落到下面的 to_numpy 兜底 —— 结果对不对，
            #     但慢了一个数量级，而且掩盖了"这个 API 不存在"这个事实。）
            v = float(_scalar((g * g).sum()))
            rows.append([i, int(p.numel()), v])
        except Exception:                            # noqa: BLE001
            try:                                     # 兜底：拷回主机用 numpy
                arr = np.asarray(g.to_numpy(), dtype=np.float64)
                rows.append([i, int(p.numel()), float(np.square(arr).sum())])
            except Exception as exc2:                # noqa: BLE001
                rows.append([i, int(p.numel()), "err:%r" % (exc2,)])
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"n": len(rows), "rows": rows,
                       "names": list(names) if names is not None else None}, f)
        print("[dpdump] 已写出 %d 个参数的梯度平方和 → %s" % (len(rows), path), flush=True)
    except OSError as exc:                           # noqa: BLE001
        print("[dpdump] 写文件失败（%r）" % (exc,), flush=True)


def _check_overlap_stats(st, world):
    """重叠路径的**硬自检**：世界>1 时它必须真的产生了通信时间。

    2026-11-21 实测（2×4090, `--dp 2`, mode=host, 13 桶）：
    `[dp-ov] comm=0.00ms exposed=0.03ms pending_zeroed=True` —— 看起来完全健康，
    但普通 `all_reduce_grads` 一次都没被调用、两个 rank 的 gnorm 相差 1e-2
    ⇒ **梯度根本没被归约，数据并行退化成"没开 DP"**，而 loss 照样在降。

    这种"静默少做工作"比慢一万倍更危险，所以宁可当场炸掉：
    `comm_ms` 几乎为 0 就是"没搬东西"的确定信号（无 P2P 时归约 3 GiB 至少几十毫秒）。
    """
    if st is None or int(world) <= 1:
        return
    try:
        comm = float(st.get("comm_ms", 0.0) or 0.0)
    except (TypeError, ValueError):
        comm = 0.0
    if comm <= 0.5:
        # 先把诊断打全：每桶耗时 / 模式 / 参数数 / missing 计数，再炸。
        try:
            per = st.get("bucket_comm_ms")
            print("[dp-ov] 诊断：mode=%s params=%s deduped=%s buckets=%s "
                  "per_bucket_ms=%s"
                  % (st.get("mode"), st.get("params"), st.get("deduped"),
                     st.get("buckets"), per), flush=True)
        except Exception:                            # noqa: BLE001
            pass
        raise RuntimeError(
            "重叠归约没有真的发生（[dp-ov] comm=%.2fms，world=%d）" % (comm, int(world)) +
            "。这说明梯度没有被归约，数据并行会退化成各卡各训（loss 仍会下降，"
            "极难发现）。修法：设 TG_DP_OVERLAP=0 用不重叠路径；"
            "若你必须用重叠路径，先修好 HostBucketTransport 的后台线程再开")


def _overlap_enabled():
    """「反向即归约」是否启用。**默认关（opt-in）**，这是 2026-11-21 实测后改的。

    为什么默认关掉：2×4090 实测（`--dp 2`，fp32，host 后端，4 步，gnorm 打 9 位小数）

    | 配置 | 普通 `all_reduce_grads` 被调用 | `[dp-ov] comm` | 两 rank 的 gnorm |
    | --- | --- | --- | --- |
    | `TG_DP_OVERLAP=0` | 是（每步 1 次）| 无 | **逐位相同**（4/4 步）|
    | 默认（重叠开）| **0 次** | **0.00 ms** | **相差 1e-2 ~ 3e-4** |

    也就是说重叠路径**根本没有真的归约梯度**（却报 `pending_zeroed=True`，看起来很正常），
    数据并行静默退化成「各卡用自己的本地梯度」—— 这比慢一万倍更危险：
    loss 照样下降，只有逐位对拍才看得出来。

    在 `docs/DP_OVERLAP_2026-11-21.md` 的 bug 修好、并且有逐位证据之前，它只能是**显式开关**。
    要开：`TG_DP_OVERLAP=1`。
    """
    v = os.environ.get("TG_DP_OVERLAP", "")
    return str(v).strip().lower() not in ("", "0", "false", "no", "off")


def _now():
    """计时统一用 perf_counter（Windows 上 time.time() 粒度 15.6 ms，不可用）。"""
    return time.perf_counter()


def _bf16_requested():
    """用户是否显式要求 bf16 GEMM（`TG_BF16=1`，与 `cuda.py` 的判定同一套取值）。

    抽出来只为一件事：本文件的 AMP 分支固定 fp16，`TG_BF16=1` 会被
    `amp_api._set()` 主动关掉 —— 那是个**静默**失效，实测没有任何日志。
    这个函数让调用点能把"被忽略"写进日志（见 main() 的 --amp 分支）。
    """
    return str(os.environ.get("TG_BF16", "")).strip().lower() in (
        "1", "true", "yes", "on")


def _scalar(t):
    """0 维张量 → float（CUDA 上 `to_numpy()` 返回 0 维数组）。"""
    v = t.to_numpy() if hasattr(t, "to_numpy") else t
    if isinstance(v, (int, float)):
        return float(v)
    return float(np.asarray(v).reshape(-1)[0])


def _gib(nbytes):
    return float(nbytes) / float(1 << 30)


def warn_no_tensor_core(caps=None, rt=None):
    """cc < 7.0（Pascal 及更早，如 P100）时打印一次警告：ORV 的加速路径不成立。

    为什么要在启动时明说：ORV 相对 PyTorch 的加速主要来自 **fp16/bf16 tensor-core
    GEMM 与融合内核**。P100 没有 Tensor Core，这些路径全部失效，剩下的是"每算子多次
    launch"的相对劣势 —— 实测（`docs/P100_MEASURED_2026-11-21.md`）：
    B=2 快 18% 但显存 +26%，B=4 打平而显存 +37%，综合不如 PyTorch。
    用户不知道这一点时，会以为"引擎慢"，而不是"这张卡不适用"。

    参数（都为测试留口）：
      caps : 直接传 `rt.device_caps()` 的返回（不给就自己探）
      rt   : 运行时对象（不给用 `T._cuda()`）
    返回 caps 或 None；**任何探测失败都静默**（不能因为提示而让训练起不来）。
    """
    if os.environ.get("TG_NO_GPU_WARN", "").strip().lower() not in ("", "0", "false", "no", "off"):
        return caps
    if caps is None:
        try:
            rt = rt or T._cuda()
            caps = rt.device_caps()
        except Exception:                        # noqa: BLE001  探测失败不阻断训练
            return None
    if not isinstance(caps, dict) or caps.get("fp16_arith"):
        return caps
    cc = caps.get("cc") or (0, 0)
    try:
        ccs = "%d.%d" % (int(cc[0]), int(cc[1]))
    except Exception:                            # noqa: BLE001
        ccs = str(cc)
    print("[orv] WARN 这张 GPU 的计算能力是 cc=%s，**没有 Tensor Core**。"
          "ORV 的加速来自 fp16/bf16 tensor-core GEMM 与融合内核，在此类卡上不成立；"
          "实测 P100：B=2 快 18%% 但显存 +26%%，B=4 打平而显存 +37%%。"
          "修法：训练请用 PyTorch，或改用 V100/A100/4090/5090 及以上；"
          "若仍要在此卡跑，加 --grad-ckpt（或 --grad-ckpt-layers N）降显存，"
          "并设 TG_NO_GPU_WARN=1 关闭本提示。"
          "详见 docs/P100_MEASURED_2026-11-21.md" % ccs, flush=True)
    return caps


def _is_finite(x):
    """NaN / Inf 判定（`x` 可以是 float、numpy 标量或 None）。"""
    if x is None:
        return False
    try:
        return bool(np.isfinite(float(x)))
    except (TypeError, ValueError):
        return False


def _jsonable(obj):
    """把 cfg 变成可 json 的 dict（`csa_cfg` / `_csa_mod` 是对象，落盘前剔除）。"""
    out = {}
    for k, v in dict(obj).items():
        if isinstance(v, (int, float, bool, str)) or v is None:
            out[k] = v
    return out


def _npy_header(f):
    """读 `.npy` 头，返回 `(shape, dtype)`；只读约 1 KB，不加载数据。

    自己解析而不用 `np.lib.format.read_array_header_*` / `_read_array_header`：
    后者在 numpy 2.x 被改名/移除（实测远端 numpy 2.4.6 取不到 `_read_array_header`），
    而 `.npy` 头格式本身是**稳定**的（magic + version + 2 或 4 字节头长 + 字典 repr）。
    """
    magic = f.read(6)
    if magic != NPY_MAGIC:
        raise ValueError("不是 .npy 数据（magic=%r）。修法：确认文件没被截断/改后缀" % (magic,))
    ver = f.read(2)
    if len(ver) != 2:
        raise ValueError("npy 头被截断（version 缺失）。修法：重新导出该分片")
    major = ver[0]
    if major == 1:
        raw = f.read(2)
        if len(raw) != 2:
            raise ValueError("npy v1 头被截断。修法：重新导出该分片")
        hlen = struct.unpack("<H", raw)[0]
    elif major in (2, 3):
        raw = f.read(4)
        if len(raw) != 4:
            raise ValueError("npy v%d 头被截断。修法：重新导出该分片" % (major,))
        hlen = struct.unpack("<I", raw)[0]
    else:
        raise ValueError("不支持的 npy 版本 %r。修法：用 numpy<3 重新导出" % (ver,))
    text = f.read(hlen).decode("latin1")
    descr = ast.literal_eval(text)
    return tuple(int(x) for x in descr["shape"]), np.dtype(descr["descr"])


def _npz_members(path):
    with zipfile.ZipFile(path) as zf:
        return zf.namelist()


def _npz_array_header(path, member):
    with zipfile.ZipFile(path) as zf:
        with zf.open(member) as f:
            return _npy_header(f)


_BIN_DTYPES = {"uint16": np.uint16, "int16": np.int16,
               "uint32": np.uint32, "int32": np.int32, "int64": np.int64}


# ═════════════════════════════════════════════════════════════════════════
# 数据层：分片探测 + 双重打乱 + 断点位置
# ═════════════════════════════════════════════════════════════════════════
class ShardInfo(object):
    """一个分片的元信息（**只读头部**，不加载数据）。"""

    __slots__ = ("path", "fmt", "n_rows", "width", "n_tokens", "n_windows", "has_labels")

    def __init__(self, path, fmt, n_rows=None, width=None, n_tokens=None,
                 n_windows=None, has_labels=False):
        self.path = path
        self.fmt = fmt
        self.n_rows = n_rows
        self.width = width
        self.n_tokens = n_tokens
        self.n_windows = int(n_windows or 0)
        self.has_labels = bool(has_labels)

    def __repr__(self):
        return ("ShardInfo(%s, fmt=%s, rows=%s, width=%s, tokens=%s, windows=%d)"
                % (os.path.basename(self.path), self.fmt, self.n_rows, self.width,
                   self.n_tokens, self.n_windows))


def expand_data_paths(specs):
    """把 `--data` 展开成**分片文件列表**（目录 / 通配符 / 单文件都接受）。

    目录只取**顶层**分片（与 `train_v3.PackedDataset` 一致）；要递归请写
    `dir/**/*.npz` 这种显式通配符（`**` 走 `glob(recursive=True)`）。
    """
    out, seen = [], set()
    for spec in specs or []:
        spec = os.path.expanduser(str(spec))
        got = []
        if os.path.isdir(spec):
            for ext in ("*.npz", "*.npy", "*.bin", "*.tg"):
                got.extend(glob.glob(os.path.join(spec, ext)))
        elif os.path.isfile(spec):
            got.append(spec)
        else:
            got.extend(glob.glob(spec, recursive=True))
        got = [p for p in got if os.path.isfile(p)
               and os.path.splitext(p)[1].lower() in (".npz", ".npy", ".bin", ".tg")]
        got.sort()
        for p in got:
            key = os.path.normcase(os.path.abspath(p))
            if key in seen:
                continue
            seen.add(key)
            out.append(os.path.abspath(p))
    if not out:
        raise SystemExit(
            "--data 没有匹配到任何分片（.npz / .npy / .bin）：%r\n"
            "修法：① 指到真正的分片目录（真 V3 语料是 "
            "D:\\TGAI-V3-1.5B\\01_corpus\\packed512\\s512 这类 part-*.npz 目录）；"
            "② 或用通配符 D:\\path\\**\\*.npz。" % (list(specs or []),))
    return out


def probe_shard(path, seq, bin_dtype=None):
    """探测一个分片的格式与规模（**只读头部**，20~40 MB 的分片不会被读进来）。"""
    low = path.lower()
    ext = os.path.splitext(low)[1]
    seq = int(seq)
    if ext == ".npz":
        members = _npz_members(path)
        if "input_ids.npy" not in members:
            raise SystemExit(
                "%s 里没有 input_ids.npy（成员：%s）。修法：这不是 data_v3.py 产出的打包分片；"
                "要么换目录，要么用 --data 指到正确的分片" % (path, members[:6]))
        shape, _dtype = _npz_array_header(path, "input_ids.npy")
        if len(shape) != 2:
            raise SystemExit("input_ids 形状应为 (N,T)，实际 %s：%s。修法：重新打包"
                             % (shape, path))
        n_rows, width = int(shape[0]), int(shape[1])
        return ShardInfo(path, "npz", n_rows=n_rows, width=width,
                         n_tokens=n_rows * width, n_windows=n_rows * (width // seq),
                         has_labels=("labels.npy" in members))
    if ext == ".npy":
        with open(path, "rb") as f:
            shape, _dtype = _npy_header(f)
        if len(shape) == 2:
            n_rows, width = int(shape[0]), int(shape[1])
            return ShardInfo(path, "npy2d", n_rows=n_rows, width=width,
                             n_tokens=n_rows * width, n_windows=n_rows * (width // seq))
        if len(shape) == 1:
            n_tok = int(shape[0])
            return ShardInfo(path, "stream", n_tokens=n_tok, n_windows=n_tok // seq)
        raise SystemExit("npy 张量维度应为 1 或 2，实际 %s：%s。修法：导出成 (N,T) 或扁平流"
                         % (shape, path))
    if ext == ".tg":
        from tgai_go.train import tg_corpus as _TGC
        md = _TGC.tg_shard_probe(path)
        shp = md["shape"]
        if len(shp) == 2:
            n_rows, width = int(shp[0]), int(shp[1])
            return ShardInfo(path, "tg", n_rows=n_rows, width=width,
                             n_tokens=n_rows * width,
                             n_windows=n_rows * (width // seq),
                             has_labels=md.get("has_labels", False))
        if len(shp) == 1:
            n_tok = int(shp[0])
            return ShardInfo(path, "tg", n_tokens=n_tok,
                             n_windows=n_tok // seq,
                             has_labels=md.get("has_labels", False))
        raise SystemExit("TG shard 的 input_ids 维度应为 1 或 2，实际 %s：%s"
                         % (shp, path))
    # .bin
    if not bin_dtype:
        raise SystemExit(
            "%s 是裸 .bin，但没给 --bin-dtype。修法：显式给 --bin-dtype uint16|uint32"
            "（**不能猜**：猜错 dtype 不会报错，只会把 token 读成垃圾）。"
            "真 V3 语料都是 .npz，不需要这个参数。" % (path,))
    dt = _BIN_DTYPES.get(str(bin_dtype))
    if dt is None:
        raise SystemExit("--bin-dtype 只支持 %s，收到 %r" % (sorted(_BIN_DTYPES), bin_dtype))
    n_tok = os.path.getsize(path) // int(np.dtype(dt).itemsize)
    return ShardInfo(path, "bin", n_tokens=n_tok, n_windows=n_tok // seq)


class PackedCorpus(object):
    """打包分片语料：分片级 + 分片内双重打乱，位置可精确续训。

    状态只有 4 个数：`epoch` / `rank`（第几个分片，按打乱后的序）/ `offset`（分片内第几个
    窗口）/ `consumed`（累计取过多少窗口）。`take()` 一次推进窗口。

    `seq` 不能整除分片宽度时，每行尾部余数被丢弃（启动时打印 WARN，不静默）。
    """

    CACHE_MAX = 2                       # 常驻几个分片（每个 20~40 MB）
    ORDER_CACHE = 16                    # 分片内顺序表缓存条数

    def __init__(self, paths, seq, seed=42, bin_dtype=None, vocab=None, verbose=True):
        self.seq = int(seq)
        self.seed = int(seed)
        self.bin_dtype = bin_dtype
        self.vocab = None if vocab is None else int(vocab)
        self.infos = []
        t0 = _now()
        for p in paths:
            info = probe_shard(p, self.seq, bin_dtype=bin_dtype)
            if info.n_windows <= 0:
                if verbose:
                    print("[data] SKIP %s (windows=0, width=%s < seq=%d)"
                          % (os.path.basename(p), info.width, self.seq), flush=True)
                continue
            if info.fmt in ("npz", "npy2d") and (info.width % self.seq) and verbose:
                print("[data] WARN %s width=%d not divisible by seq=%d; "
                      "tail %d tokens/row dropped"
                      % (os.path.basename(p), info.width, self.seq,
                         info.width % self.seq), flush=True)
            self.infos.append(info)
        if not self.infos:
            raise SystemExit("所有分片都切不出 seq=%d 的窗口。修法：检查 --seq 与分片宽度"
                             "（真 V3 分片是 512/1024/2048）" % (self.seq,))
        self.scan_sec = _now() - t0
        self.n_shards = len(self.infos)
        self._wins = [i.n_windows for i in self.infos]
        self.total_windows = int(sum(self._wins))
        self.total_tokens = int(sum(i.n_tokens for i in self.infos))
        self.n_no_labels = sum(1 for i in self.infos if not i.has_labels
                               and i.fmt == "npz")
        self._cache = {}
        self._orders = {}
        self._shard_orders = {}
        self._max_id_seen = -1
        self.epoch = 0
        self.rank = 0
        self.offset = 0
        self.consumed = 0

    # ---- 顺序（只由 seed / epoch / 物理分片号 决定 ⇒ 可精确复现）----
    def shard_order(self, epoch):
        got = self._shard_orders.get(int(epoch))
        if got is None:
            rng = np.random.default_rng(self.seed + int(epoch) * 100003)
            got = rng.permutation(self.n_shards).astype(np.int64)
            if len(self._shard_orders) > 4:
                self._shard_orders.clear()
            self._shard_orders[int(epoch)] = got
        return got

    def _orders_for_epoch(self, epoch):
        """每个 rank（= shard_order 中的位置）的分片内窗口顺序。

        ★ 2026-12-16 对齐 PyTorch `train_v3.PackedDataset.order(epoch)`：
          同一个 RNG（`seed + epoch*100003`）先 `permutation(n_shards)` 得分片顺序，
          再按该顺序**依次** `permutation(n_windows[si])` 得分片内顺序。
          旧实现给每个分片单独用 `mix=seed*1000003+epoch*100003+si*7919` 起 RNG，
          与 PyTorch 的窗口顺序不一致（同 seed/同分片/同 epoch 下 batch 内容不同）
          ⇒ 生产配置逐 step 对拍必须对齐数据顺序。
        """
        key = int(epoch)
        got = self._orders.get(key)
        if got is None:
            rng = np.random.default_rng(self.seed + key * 100003)
            shard_order = rng.permutation(self.n_shards).astype(np.int64)
            got = []
            for si in shard_order:
                got.append(rng.permutation(int(self._wins[int(si)])).astype(np.int64))
            if len(self._orders) > self.ORDER_CACHE:
                self._orders.clear()
            self._orders[key] = got
        return got

    def window_order(self, epoch, rank):
        return self._orders_for_epoch(epoch)[int(rank)]

    def rewind(self, epoch=0, rank=0, offset=0):
        """把读取游标拨到 (epoch, rank, offset)，用于验证集固定顺序（PyT epoch=999）。"""
        self.epoch = int(epoch)
        self.rank = int(rank)
        self.offset = int(offset)

    # ---- 取数据 ----
    def _load(self, si):
        got = self._cache.get(si)
        if got is not None:
            return got
        info = self.infos[si]
        if info.fmt == "npz":
            with np.load(info.path) as z:
                ids = np.asarray(z["input_ids"])
                lab = np.asarray(z["labels"]) if "labels" in z.files else None
                seg = np.asarray(z["seg_id"]) if "seg_id" in z.files else None
        elif info.fmt == "npy2d":
            ids = np.load(info.path, mmap_mode="r")
            lab, seg = None, None
        elif info.fmt == "bin":
            ids = np.memmap(info.path, dtype=_BIN_DTYPES[str(self.bin_dtype)], mode="r")
            lab, seg = None, None
        elif info.fmt == "tg":
            from tgai_go.train import tg_corpus as _TGC
            _d = _TGC.tg_load_shard(info.path)
            ids = np.asarray(_d["input_ids"])
            lab = np.asarray(_d["labels"]) if _d.get("labels") is not None else None
            seg = np.asarray(_d["seg_id"]) if _d.get("seg_id") is not None else None
        else:                                   # pragma: no cover
            raise SystemExit("未知分片格式 %r" % (info.fmt,))
        got = (ids, lab, seg)
        if len(self._cache) >= self.CACHE_MAX:
            self._cache.pop(next(iter(self._cache)))
        self._cache[si] = got
        return got

    def _window(self, si, k):
        info = self.infos[si]
        ids, lab, seg = self._load(si)
        Tlen = self.seq
        if info.fmt in ("npz", "npy2d") or (info.fmt == "tg" and info.n_rows is not None):
            n_win = info.width // Tlen
            row = int(k) // n_win
            off = (int(k) % n_win) * Tlen
            sl = slice(off, off + Tlen)
            x = np.asarray(ids[row, sl], np.int64)
            y = (np.asarray(lab[row, sl], np.int64) if lab is not None else x.copy())
            s = (np.asarray(seg[row, sl], np.int64) if seg is not None
                 else np.zeros(Tlen, np.int64))
        else:                                   # 扁平 token 流
            off = int(k) * Tlen
            x = np.asarray(ids[off:off + Tlen], np.int64)
            y = x.copy()
            s = np.zeros(Tlen, np.int64)
        if x.size != Tlen:
            raise SystemExit("%s 第 %d 个窗口不足 %d 个 token。修法：分片被截断，重新导出"
                             % (os.path.basename(info.path), k, Tlen))
        lo, hi = int(x.min()), int(x.max())
        if hi > self._max_id_seen:
            self._max_id_seen = hi
        if lo < 0:
            raise SystemExit("input_ids 出现负值（min=%d）：%s。修法：分片被写坏，重新打包"
                             % (lo, info.path))
        if self.vocab is not None and hi >= self.vocab:
            raise SystemExit(
                "token id %d >= --vocab %d（%s）。修法：词表必须与分片一致"
                "（真 V3 是 vocab=96000，分片 id 在 0..95999）。"
                "传错不会影响任何 shape 检查，只会把 embedding 查错，所以这里直接拦下。"
                % (hi, self.vocab, os.path.basename(info.path)))
        return x, y, s

    def _next(self):
        while True:
            if self.rank >= self.n_shards:
                self.epoch += 1
                self.rank = 0
                self.offset = 0
            si = int(self.shard_order(self.epoch)[self.rank])
            n = self._wins[si]
            if n <= 0 or self.offset >= n:
                self.rank += 1
                self.offset = 0
                continue
            k = int(self.window_order(self.epoch, self.rank)[self.offset])
            self.offset += 1
            self.consumed += 1
            return self._window(si, k)

    def take(self, batch=1):
        """取 `batch` 个窗口 → `(ids (B,T) int64, labels (B,T) int64, seg (B,T) int64)`。"""
        xs, ys, ss = [], [], []
        for _ in range(int(batch)):
            x, y, s = self._next()
            xs.append(x)
            ys.append(y)
            ss.append(s)
        return np.stack(xs), np.stack(ys), np.stack(ss)

    def check_vocab(self, n_rows=512, verbose=True):
        """开训前先扫第一个分片的头部：max(token id) 必须 < vocab（早失败）。"""
        ids, _lab, _seg = self._load(0)
        info = self.infos[0]
        if info.fmt in ("npz", "npy2d") or (info.fmt == "tg" and info.n_rows is not None):
            n = min(int(info.n_rows), int(n_rows))
            block = np.asarray(ids[:n])
        else:
            n = min(int(info.n_tokens), int(n_rows) * self.seq)
            block = np.asarray(ids[:n])
        hi = int(block.max()) if block.size else -1
        lo = int(block.min()) if block.size else 0
        if verbose:
            print("[data] vocab check: first %d rows of %s -> id range [%d, %d]"
                  % (n, os.path.basename(info.path), lo, hi), flush=True)
        if lo < 0:
            raise SystemExit("input_ids 出现负值（min=%d）：%s。修法：分片被写坏，重新打包"
                             % (lo, info.path))
        if self.vocab is not None and hi >= self.vocab:
            raise SystemExit(
                "token id %d >= --vocab %d（%s）。修法：词表必须与分片一致"
                "（真 V3 是 vocab=96000，分片 id 在 0..95999）"
                % (hi, self.vocab, os.path.basename(info.path)))
        return hi

    # ---- 断点 ----
    def state_dict(self):
        return {"epoch": int(self.epoch), "rank": int(self.rank),
                "offset": int(self.offset), "consumed": int(self.consumed),
                "n_shards": int(self.n_shards), "seq": int(self.seq),
                "seed": int(self.seed), "windows_per_epoch": int(self.total_windows)}

    def load_state_dict(self, st):
        if int(st.get("seq", -1)) != self.seq:
            raise SystemExit("数据位置与当前 --seq 不一致：checkpoint seq=%s，本次 seq=%d。"
                             "修法：续训要保持 --seq 不变（改 seq 等于换了数据切法）"
                             % (st.get("seq"), self.seq))
        if int(st.get("n_shards", -1)) != self.n_shards:
            raise SystemExit("数据分片数不一致：checkpoint %s，本次 %d。"
                             "修法：续训要用同一批分片（--data 指回原目录）"
                             % (st.get("n_shards"), self.n_shards))
        self.epoch = int(st["epoch"])
        self.rank = int(st["rank"])
        self.offset = int(st["offset"])
        self.consumed = int(st["consumed"])
        return self

    def stats(self):
        return {"shards": self.n_shards, "windows": self.total_windows,
                "tokens": self.total_tokens, "seq": self.seq,
                "tokens_per_epoch": self.total_windows * self.seq,
                "shards_without_labels": int(self.n_no_labels),
                "max_id_seen": int(self._max_id_seen),
                "scan_sec": round(self.scan_sec, 3)}


# ═════════════════════════════════════════════════════════════════════════
# 参数遍历 / 存档（与 ckpt 的目录约定兼容，但 fp32 逐张量落盘）
# ═════════════════════════════════════════════════════════════════════════
def param_slots(P):
    """按 `v3_train_cli.params_of` **完全相同**的顺序产出 `(name, container, key)`。

    名字只用于存档自检（续训时逐个校验），所以取 `layers.3.csa.wq` / `layers.0.W1.2`
    这种可读形式。
    """
    yield "emb", P, "emb"
    yield "ln_f", P, "ln_f"
    yield "head", P, "head"
    for i, L in enumerate(P["layers"]):
        for k, v in L.items():
            if isinstance(v, dict):
                for kk, t in v.items():
                    if t is not None:
                        yield "layers.%d.%s.%s" % (i, k, kk), v, kk
            elif isinstance(v, list):
                for j in range(len(v)):
                    yield "layers.%d.%s.%d" % (i, k, j), v, j
            else:
                yield "layers.%d.%s" % (i, k), L, k


def param_names(P):
    return [n for n, _c, _k in param_slots(P)]


def param_names_aligned(P, params):
    """与 `CLI.params_of(P)` 同序的参数名（按 id 去重：tie_embeddings 时 head==emb 只留首次）。

    `param_names(P)` 有 1091 项而 `params_of(P)` 是 1090（tie 时 head 被去重）——不能直接 zip。
    """
    names, ids = [], []
    seen = set()
    for n, cont, key in param_slots(P):
        t = cont[key]
        if t is None:
            continue
        k = id(t)
        if k in seen:
            continue
        seen.add(k)
        names.append(n)
        ids.append(k)
    if ids == [id(p) for p in params]:
        return names
    print("[dpdump] WARN param_names_aligned: id order != params order — omitting names", flush=True)
    return None


def _to_np(t):
    if isinstance(t, np.ndarray):
        return np.ascontiguousarray(t, np.float32)
    return np.ascontiguousarray(np.asarray(t.to_numpy()), np.float32)


def save_params(dirpath, P):
    """把每个参数存成 `params/<序号>_<名字>.npy`（fp32，逐张量落盘，峰值=单张量）。"""
    os.makedirs(dirpath, exist_ok=True)
    n = 0
    for i, (name, cont, key) in enumerate(param_slots(P)):
        np.save(os.path.join(dirpath, "%06d_%s" % (i, name)), _to_np(cont[key]))
        n += 1
    return n


def load_params(dirpath, P):
    """把 `save_params` 的产物**原地**写回已有张量（CUDA 走 `copy_h2d_into`，不新分配）。"""
    slots = list(param_slots(P))
    files = sorted(glob.glob(os.path.join(dirpath, "*.npy")))
    if len(files) != len(slots):
        raise SystemExit(
            "参数个数不一致：checkpoint %d 个，当前模型 %d 个。"
            "修法：续训必须用同一套 --d/--layers/--E/--n_q/--d_ff/--vocab/--csa"
            % (len(files), len(slots)))
    rt = None
    for i, ((name, cont, key), path) in enumerate(zip(slots, files)):
        base = os.path.basename(path)
        want = "%06d_%s.npy" % (i, name)
        if base != want:
            raise SystemExit("参数名不一致：checkpoint 里是 %s，当前模型期望 %s。"
                             "修法：模型结构与 checkpoint 不同"
                             "（--d/--layers/--E/--n_q/--d_ff/--vocab/--csa 必须一致）"
                             % (base, want))
        arr = np.ascontiguousarray(np.load(path), np.float32)
        t = cont[key]
        if tuple(int(s) for s in t.shape) != tuple(arr.shape):
            raise SystemExit("参数 %s 形状不一致：checkpoint %s，当前 %s。"
                             "修法：模型结构必须与 checkpoint 完全一致"
                             % (name, tuple(arr.shape), tuple(t.shape)))
        if getattr(t, "device", "cpu") == "cuda":
            if rt is None:
                rt = T._cuda()
            rt.copy_h2d_into(t._gpu, arr)
        else:
            np.copyto(t.data, arr)
    return len(slots)


def _buffer_to_np(buf):
    if isinstance(buf, np.ndarray):
        return np.ascontiguousarray(buf, np.float32)
    return np.ascontiguousarray(T._cuda().d2h(buf), np.float32)


def _load_into_buffer(buf, arr):
    arr = np.ascontiguousarray(arr, np.float32)
    if isinstance(buf, np.ndarray):
        if tuple(buf.shape) != tuple(arr.shape):
            raise SystemExit("优化器状态形状不一致：%s vs %s。修法：同一模型才能续训"
                             % (tuple(buf.shape), tuple(arr.shape)))
        np.copyto(buf, arr)
    else:
        T._cuda().copy_h2d_into(buf, arr)


def _buffer_to_np_raw(buf):
    """保留原 dtype 的 d2h。

    ★ 绝不能用 `_buffer_to_np`：它强制 `astype(np.float32)`，
    而 `Fp16MomAdamW(state="bf16")` 的 m16/v16 是 **uint16 存 bf16 位模式**，
    按数值转 fp32 会把位模式当数字解释，读回来是垃圾 ⇒ 续训静默出错。
    """
    if isinstance(buf, np.ndarray):
        return np.ascontiguousarray(buf)
    return np.ascontiguousarray(T._cuda().d2h(buf))


def _load_into_buffer_raw(buf, arr):
    """按原 dtype 灌回；**dtype 不符必须立刻报错**，不许静默转换。"""
    arr = np.ascontiguousarray(arr)
    if tuple(buf.shape) != tuple(arr.shape):
        raise SystemExit("优化器状态形状不一致：%s vs %s。修法：同一模型才能续训"
                         % (tuple(buf.shape), tuple(arr.shape)))
    if buf.dtype != arr.dtype:
        raise SystemExit(
            "优化器状态 dtype 不一致：checkpoint %s vs 当前 %s。"
            "修法：用存盘时相同的 --opt-state（fp16/bf16）续训"
            % (arr.dtype, buf.dtype))
    if isinstance(buf, np.ndarray):
        np.copyto(buf, arr)
    else:
        T._cuda().copy_h2d_into(buf, arr)


def _save_optimizer_m16(dirpath, opt):
    """`Fp16MomAdamW` 的 `(t, m16/v16 逐张量)` 落盘（保留 fp16 / uint16-bf16 原 dtype）。"""
    os.makedirs(dirpath, exist_ok=True)
    n = len(opt.params)
    if len(opt.m16) != n or len(opt.v16) != n:
        raise SystemExit("fp16mom 状态长度与参数数不符（%d/%d vs %d）。修法：优化器被换过？"
                         % (len(opt.m16), len(opt.v16), n))
    dt = None
    for i in range(n):
        m = _buffer_to_np_raw(opt.m16[i])
        v = _buffer_to_np_raw(opt.v16[i])
        if dt is None:
            dt = str(m.dtype)
        elif str(m.dtype) != dt:
            raise SystemExit("m16 各张量 dtype 不一致（%s vs %s）" % (dt, m.dtype))
        if str(v.dtype) != dt:
            raise SystemExit("v16 dtype 与 m16 不一致（%s vs %s）" % (v.dtype, dt))
        np.save(os.path.join(dirpath, "%06d_m" % i), m)
        np.save(os.path.join(dirpath, "%06d_v" % i), v)
    with open(os.path.join(dirpath, "t.txt"), "w", encoding="utf-8") as f:
        f.write("%d\n" % int(getattr(opt, "t", 0)))
    with open(os.path.join(dirpath, "dtype.txt"), "w", encoding="utf-8") as f:
        f.write("%s\n" % dt)
    return n


def _load_optimizer_m16(dirpath, opt):
    n = len(opt.params)
    mfiles = sorted(glob.glob(os.path.join(dirpath, "*_m.npy")))
    vfiles = sorted(glob.glob(os.path.join(dirpath, "*_v.npy")))
    if len(mfiles) != n or len(vfiles) != n:
        raise SystemExit("fp16mom 状态个数不一致：checkpoint %d/%d，当前参数 %d。"
                         "修法：同一模型才能续训" % (len(mfiles), len(vfiles), n))
    for i in range(n):
        _load_into_buffer_raw(opt.m16[i], np.load(mfiles[i]))
        _load_into_buffer_raw(opt.v16[i], np.load(vfiles[i]))
    tp = os.path.join(dirpath, "t.txt")
    opt.t = int(open(tp, encoding="utf-8").read().strip()) if os.path.exists(tp) else 0
    return n


def _save_muon_optimizer(dirpath, opt):
    """ORV `Muon` 状态落盘：2D 参数的动量 buf（保留 fp16/fp32 原 dtype）、
    非 2D 的 Adam m/v、t、is2d/flags。CUDA 缓冲按原 dtype 原样 d2h。"""
    os.makedirs(dirpath, exist_ok=True)
    n = len(opt.params)
    if len(opt.buf) != n:
        raise SystemExit("Muon 动量长度与参数数不符（%d vs %d）。修法：优化器被换过？"
                         % (len(opt.buf), n))
    is2d = [bool(x) for x in getattr(opt, "_is2d", [True] * n)]
    for i in range(n):
        if is2d[i]:
            np.save(os.path.join(dirpath, "%06d_buf" % i),
                    _buffer_to_np_raw(opt.buf[i]))
        else:
            np.save(os.path.join(dirpath, "%06d_m" % i),
                    _buffer_to_np_raw(opt._adam_m[i]))
            np.save(os.path.join(dirpath, "%06d_v" % i),
                    _buffer_to_np_raw(opt._adam_v[i]))
    meta = {"kind": "muon", "n": n, "t": int(getattr(opt, "t", 0)),
            "is2d": is2d,
            "fp16_mom": bool(getattr(opt, "fp16_mom", False)),
            "adjust_mode": str(getattr(opt, "adjust_mode", "original")),
            "ns_steps": int(getattr(opt, "ns_steps", 5))}
    with open(os.path.join(dirpath, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    return n


def _load_muon_optimizer(dirpath, opt):
    n = len(opt.params)
    mp = os.path.join(dirpath, "meta.json")
    meta = json.load(open(mp, encoding="utf-8")) if os.path.exists(mp) else {}
    if meta and int(meta.get("n", n)) != n:
        raise SystemExit("Muon 状态参数个数不一致：checkpoint %s，当前 %d。"
                         "修法：同一模型才能续训" % (meta.get("n"), n))
    is2d = [bool(x) for x in getattr(opt, "_is2d", [True] * n)]
    if meta.get("is2d") is not None and list(meta["is2d"]) != is2d:
        raise SystemExit("Muon 状态 2D/非2D 分布与当前优化器不一致（模型/优化器被换过？）")
    for i in range(n):
        if is2d[i]:
            p = os.path.join(dirpath, "%06d_buf.npy" % i)
            if not os.path.exists(p):
                raise SystemExit("Muon checkpoint 缺少动量文件 %s" % p)
            _load_into_buffer_raw(opt.buf[i], np.load(p))
        else:
            for tag, lst in (("m", opt._adam_m), ("v", opt._adam_v)):
                p = os.path.join(dirpath, "%06d_%s.npy" % (i, tag))
                if not os.path.exists(p):
                    raise SystemExit("Muon checkpoint 缺少 Adam 状态文件 %s" % p)
                _load_into_buffer_raw(lst[i], np.load(p))
    opt.t = int(meta.get("t", 0))
    return n


def _save_adafactor_optimizer(dirpath, opt):
    """ORV Adafactor 状态落盘：row/col/sq/mom 缓冲（保留原 dtype）+ 每参数 t。"""
    os.makedirs(dirpath, exist_ok=True)
    n = len(opt.params)
    tlist = list(getattr(opt, "_t", [0] * n))
    if len(tlist) != n:
        raise SystemExit("Adafactor _t 长度与参数数不符（%d vs %d）" % (len(tlist), n))
    for i in range(n):
        for tag in ("row", "col", "sq", "mom"):
            lst = getattr(opt, tag, None)
            if lst is None or lst[i] is None:
                continue
            np.save(os.path.join(dirpath, "%06d_%s" % (i, tag)),
                    _buffer_to_np_raw(lst[i]))
    meta = {"kind": "adafactor", "n": n, "t": tlist,
            "beta1": getattr(opt, "beta1", None),
            "eps1": float(getattr(opt, "eps1", 1e-30)),
            "eps2": float(getattr(opt, "eps2", 1e-3)),
            "clip": float(getattr(opt, "clip", 0.0)),
            "decay_rate": float(getattr(opt, "decay_rate", -0.8)),
            "wd": float(getattr(opt, "wd", 0.0)),
            "scale_parameter": bool(getattr(opt, "scale_parameter", False))}
    with open(os.path.join(dirpath, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    return n


def _load_adafactor_optimizer(dirpath, opt):
    n = len(opt.params)
    mp = os.path.join(dirpath, "meta.json")
    meta = json.load(open(mp, encoding="utf-8")) if os.path.exists(mp) else {}
    if meta and int(meta.get("n", n)) != n:
        raise SystemExit("Adafactor 状态参数个数不一致：checkpoint %s，当前 %d。"
                         "修法：同一模型才能续训" % (meta.get("n"), n))
    for i in range(n):
        for tag in ("row", "col", "sq", "mom"):
            lst = getattr(opt, tag, None)
            buf = None if lst is None else lst[i]
            p = os.path.join(dirpath, "%06d_%s.npy" % (i, tag))
            if buf is None:
                if os.path.exists(p):
                    raise SystemExit("Adafactor checkpoint 有 %s 而当前优化器对应状态为空" % p)
                continue
            if not os.path.exists(p):
                raise SystemExit("Adafactor checkpoint 缺少状态文件 %s" % p)
            _load_into_buffer_raw(buf, np.load(p))
    if meta.get("t") is not None:
        if len(meta["t"]) != n:
            raise SystemExit("Adafactor checkpoint t 列表长度不一致")
        opt._t = [int(x) for x in meta["t"]]
    return n


def save_optimizer(dirpath, opt, half=True):
    """AdamW 的 `(t, m/v 逐张量)` 落盘（目录名与 `ckpt` 的 `opt/` 约定一致）。

    ★ 2026-11-16：默认按 **fp16** 存 m/v。原因（实测）：1.5B 模型一个 checkpoint
      是 params 6 GB + m 6 GB + v 6 GB = **18 GB**，三次滚动就 54 GB，
      把 V100 的 D 盘（剩余 46 GB）写满并报 `OSError: ... 0 written`。
      Adam 的一阶/二阶矩降到 fp16 是业界常规做法（相对误差 ~5e-4，远小于 lr 本身），
      换来 checkpoint 从 18 GB 降到 **12 GB**。需要逐位复现时用 `half=False`。
    """
    if isinstance(opt, OM.MixedMuonAdamW):
        os.makedirs(dirpath, exist_ok=True)
        n_m = _save_muon_optimizer(os.path.join(dirpath, "muon"), opt.muon)
        # AdamW 组只有 embed/head/norm/conv 等小参数；用 fp32 m/v 保证续训逐位一致
        # （Muon 组占大头，其动量按原 dtype 保存，不额外降精度）。
        n_a = save_optimizer(os.path.join(dirpath, "adamw"), opt.adamw, half=False)
        with open(os.path.join(dirpath, "meta.json"), "w", encoding="utf-8") as f:
            json.dump({"kind": "muon_adamw", "n_muon": n_m, "n_adamw": n_a,
                       "t": int(getattr(opt, "t", 0))}, f,
                      ensure_ascii=False, indent=1)
        return n_m + n_a
    if isinstance(opt, T.optim.Muon):
        return _save_muon_optimizer(dirpath, opt)
    if isinstance(opt, T.optim.Adafactor):
        return _save_adafactor_optimizer(dirpath, opt)
    if hasattr(opt, "m16") and hasattr(opt, "v16"):
        # Fp16MomAdamW：状态在 m16/v16（fp16 或 uint16-bf16），走保留 dtype 的实现
        return _save_optimizer_m16(dirpath, opt)
    os.makedirs(dirpath, exist_ok=True)
    n = len(opt.params)
    if len(opt.m) != n or len(opt.v) != n:
        raise SystemExit("优化器状态长度与参数数不符（%d/%d vs %d）。修法：优化器被换过？"
                         % (len(opt.m), len(opt.v), n))
    for i in range(n):
        m = _buffer_to_np(opt.m[i])
        v = _buffer_to_np(opt.v[i])
        if half:
            m = m.astype(np.float16)
            v = v.astype(np.float16)
        np.save(os.path.join(dirpath, "%06d_m" % i), m)
        np.save(os.path.join(dirpath, "%06d_v" % i), v)
    with open(os.path.join(dirpath, "t.txt"), "w", encoding="utf-8") as f:
        f.write("%d\n" % int(getattr(opt, "t", 0)))
    with open(os.path.join(dirpath, "dtype.txt"), "w", encoding="utf-8") as f:
        f.write("float16\n" if half else "float32\n")
    return n


def load_optimizer(dirpath, opt):
    if isinstance(opt, OM.MixedMuonAdamW):
        n_m = _load_muon_optimizer(os.path.join(dirpath, "muon"), opt.muon)
        n_a = load_optimizer(os.path.join(dirpath, "adamw"), opt.adamw)
        opt.t = int(max(getattr(opt.muon, "t", 0), getattr(opt.adamw, "t", 0)))
        return n_m + n_a
    if isinstance(opt, T.optim.Muon):
        return _load_muon_optimizer(dirpath, opt)
    if isinstance(opt, T.optim.Adafactor):
        return _load_adafactor_optimizer(dirpath, opt)
    if hasattr(opt, "m16") and hasattr(opt, "v16"):
        return _load_optimizer_m16(dirpath, opt)
    n = len(opt.params)
    mfiles = sorted(glob.glob(os.path.join(dirpath, "*_m.npy")))
    vfiles = sorted(glob.glob(os.path.join(dirpath, "*_v.npy")))
    if len(mfiles) != n or len(vfiles) != n:
        raise SystemExit("优化器状态个数不一致：checkpoint %d/%d，当前参数 %d。"
                         "修法：同一模型才能续训" % (len(mfiles), len(vfiles), n))
    for i in range(n):
        # 兼容 fp16 / fp32 两种落盘：统一升回 fp32 再灌进设备缓冲
        _load_into_buffer(opt.m[i], np.load(mfiles[i]).astype(np.float32))
        _load_into_buffer(opt.v[i], np.load(vfiles[i]).astype(np.float32))
    tp = os.path.join(dirpath, "t.txt")
    opt.t = int(open(tp, encoding="utf-8").read().strip()) if os.path.exists(tp) else 0
    return n


# ═════════════════════════════════════════════════════════════════════════
# 前向 + 损失（块对角掩码 / CSA 分段 / shift + ignore_index）
# ═════════════════════════════════════════════════════════════════════════
def _attention_mask(seg):
    """`seg` `(B,T)` → 加性掩码 `(B,1,T,T)` 的 ORV 张量（0 可见 / -inf 不可见）。"""
    return T.tensor(MK.seg_additive(MK.make_seg_mask(seg)))


def _ce_chunk_rows(cli_value=0):
    """`--ce-chunk` / `TG_CE_CHUNK` 解析（环境变量优先，便于 A/B 不改命令行）。

    返回**每块的 token 行数**；0 / 负数 / 解析失败 ⇒ 0（= 不分块，走原来的整块
    `logits = xh @ head.T` 路径，行为与引入本开关之前**逐位一致**）。
    """
    v = os.environ.get("TG_CE_CHUNK", "")
    if str(v).strip() not in ("", "0"):
        try:
            return max(0, int(str(v).strip()))
        except (TypeError, ValueError):
            pass
    try:
        return max(0, int(cli_value or 0))
    except (TypeError, ValueError):
        return 0


def _chunked_ce(xh, target, head, chunk):
    """把 head + CE 切成 `chunk` 行一块，**按有效 token 数加权**合并。

    ## 为什么必须配梯度重算

    只切 matmul 不重算的话，autograd 会把**每块**的 logits 留到反向（`ce_bwd` 需要
    logits 算 dlogits），峰值等于没省。所以每块都过 `CLI._checkpoint_layer`：
    前向不建图（中间量立刻释放），反向用保存的那一小块输入重跑。仓库里已验证
    重算的梯度**逐位等价**（`lab/prof/ckpt_proto.py`，max_abs = 0.000e+00）。

    ## 为什么不能"各块 mean 再平均"

    不分块的语义是 `sum(有效行) / N`（`ignore_index=-100` 的行被排除）。
    `mean_c` 的分母是**本块有效行数** `n_c`，不是块大小；先还原 `sum_c = mean_c × n_c`
    再按 `n_c / N` 加权，才等于原来的 `sum/N`。
    （仓库里记过同类坑：无效行若计入均值，loss 会偏大 —— 实测 8.09 vs 4.69。）
    """
    rows = int(xh.shape[0])
    chunk = int(chunk)
    nvalid = int((target != IGNORE_INDEX).sum())
    if chunk <= 0 or chunk >= rows or nvalid <= 0:
        logits = xh @ head.transpose(0, 1)
        return T.functional.cross_entropy(logits, target, ignore_index=IGNORE_INDEX)
    # ★ Round 36: PyTorch model_v3.py ce_chunk 分支逐字语义：
    #     for chunk: tot = tot + F.cross_entropy(logits_chunk, labels_chunk,
    #                                             ignore_index=-100, reduction='sum')
    #     loss = tot / max(1, nvalid)
    #   旧实现用每块 mean * (nc/nvalid) 再相加（每块先除再乘，舍入顺序不同）；
    #   改为 per-chunk sum（PyTorch nll sum kernel，按 nthreads(nframe) 串行线程累加），
    #   所有 chunk sum 依次 fp32 相加，最后做一次 true division。
    loss = None
    for s in range(0, rows, chunk):
        e = min(rows, s + chunk)
        tc = target[s:e]
        nc = int((tc != IGNORE_INDEX).sum())
        if nc == 0:                        # 整块被 mask 掉：对 loss 与梯度都无贡献
            continue
        xc = xh[s:e]

        def _one(xin, tc=tc):
            return T.functional.cross_entropy(
                xin @ head.transpose(0, 1), tc, ignore_index=IGNORE_INDEX, reduction='sum')

        part = CLI._checkpoint_layer(_one, xc)
        loss = part if loss is None else loss + part
    if loss is None:                       # 理论上到不了（nvalid>0 已判过）
        logits = xh @ head.transpose(0, 1)
        return T.functional.cross_entropy(logits, target, ignore_index=IGNORE_INDEX)
    return loss / float(max(1, nvalid))


def _overlap_order(P, params):
    """反向重叠归约的桶**就绪顺序**（下标排列，各 rank 必须逐字相同）。

    * 反向是前向的逆序 ⇒ 默认取 `params` 倒序（`dp_overlap.build_plan` 的默认）；
    * 但 `head` 的梯度在反向**一开始**就有（CE→logits 的 matmul 反向），而 `emb`
      的梯度要到**最后**（embedding 反向）⇒ head 提到最前、emb 压到最后，
      桶才会尽早满、尽早开始集合通信。
    * tied（`P["head"] is P["emb"]`）：同一个张量要等 embedding 那条路也累加完才完整，
      ⇒ 只能放**最后**，绝不能放最前（否则第一个桶永远等到反向结束才发）。
    """
    from . import dp_overlap as _ovl
    emb = P.get("emb")
    head = P.get("head")
    if head is not None and head is emb:
        return _ovl.plan_order_adapter(params, last=[emb])
    return _ovl.plan_order_adapter(params, first=[head] if head is not None else (),
                                   last=[emb] if emb is not None else ())


def forward_loss(P, cfg, kinds, cos, sin, ids, labels, seg,
                 top_k=2, shared=True, use_seg=True, ce_chunk=0, moe_state=None,
                 return_qk_max=False, include_aux=True):
    """一次前向 + shift 后的 CE。返回 `(loss, meta)`，`loss` 是 0 维张量。

    与参考实现（`model_v3.py:1368-1515`）对齐的三点：
      ① `seg_id` → 块对角因果掩码（`causal=False` 交给掩码，避免叠两次）；
      ② CSA 层把 `seg` 传给 `make_plan`（按文档边界池化）；
      ③ `CE(logits[:, :-1], labels[:, 1:], ignore_index=-100)`。
    """
    # ★ 2026-11-20：MoE 辅助项（对齐 HOPE V3 的 `model_v3.py::aux_loss()`）。
    #   参考公式（`model_v3.py:1079-1086` 与 `1126-1133`）：
    #       z   = (logsumexp(router_logits, -1) ** 2).mean()
    #       f   = (E / (top_k*N)) * onehot.sum(0)      # 每专家被选比例（无梯度）
    #       P   = probs.mean(0)                        # 平均路由概率（有梯度）
    #       aux = z * moe_router_z_loss + (f*P).sum() * moe_aux_alpha
    #   系数默认 0 ⇒ **行为与以前逐位相同**；用 ORV_Z_LOSS / ORV_AUX_BAL 打开。
    _aux_z, _aux_a = _aux_coefs(cfg)
    aux_terms = []
    B, Tlen = int(ids.shape[0]), int(ids.shape[1])
    d = int(cfg["d"])
    n_q = int(cfg["n_q"])
    n_kv_attn = int(cfg.get("n_kv_attn", cfg["n_kv"]))
    _g_rd = V.rope_rot_dim_cfg(cfg, d // n_q, is_global=True)
    _rope_pairs = cos if isinstance(cos, dict) else {
        "local": (cos, sin), "global": (cos, sin)}
    C = cfg.get("_csa_mod")
    csac = cfg.get("csa_cfg")
    n_csa = sum(1 for k in kinds if k == "csa")

    am = _attention_mask(seg) if use_seg else None
    qk_layers = {}
    plan = None
    if n_csa:
        plan = C.make_plan(csac, B, Tlen, seg=(seg if use_seg else None))

    x = P["emb"][ids.reshape(-1)].reshape(B, Tlen, d)
    _pad_id = cfg.get("pad_id")
    if _pad_id is not None:
        # 参考 nn.Embedding(padding_idx=pad)：该行恒 0，反向也不给该行送梯度。
        # 用 per-token 掩码（乘 0）实现，等价于 CLI._embed，但支持 B>1。
        _keep = (np.asarray(ids).reshape(-1) != int(_pad_id)).astype(np.float32)
        x = x * T.tensor(_keep.reshape(B, Tlen, 1))
    counts = {"csa": 0, "global": 0}
    # ★ 2026-11-17：**预训练有自己的层循环**（不走 `CLI.forward_logits`）。
    #   重算开关必须在**这里**生效，否则等于没开（实测内核数 6898 完全不变）。
    use_ckpt = (os.environ.get("TG_GRAD_CKPT", "") not in ("", "0", "false", "False")
                or bool((cfg or {}).get("grad_ckpt")))
    # ★ 2026-11-21：可调档位。`--grad-ckpt-layers N`（N>0）⇒ 只重算**前 N 层**，
    #   其余层照常建图。显存不够时全开、显存够时调小换速度，是"算力/显存"的连续旋钮。
    _ckpt_lim = int((cfg or {}).get("grad_ckpt_layers") or 0)
    # ★ 2026-11-24：拆成「attn 半段 / mlp 半段」，以便同时支持两种层循环：
    #   · 普通残差：h = x + attn(x); x = h + mlp(h)
    #   · AttnRes ：`v3_attnres.run_attn_res_layers` 的四段式（与真 V3 逐行对应）
    #   两种循环共用同一套半段实现，避免"两条前向各写一份"再次漂移。
    _lowmem = bool(cfg.get("lowmem", False))
    _flash = bool(cfg.get("flash", False))

    def _attn_half(x, Li, L, kind):
        xn = V.rmsnorm_orv(x, L["ln1"])
        if kind == "csa":
            _c, _s = _rope_pairs["local"]
            if return_qk_max:
                _o, _hm = C.csa_forward(xn, L["csa"], plan, _c, _s, return_attn_max=True)
                if _hm is not None:
                    qk_layers[Li] = _hm
                return _o
            return C.csa_forward(xn, L["csa"], plan, _c, _s)
        _c, _s = _rope_pairs["global"]
        if cfg.get("qk_norm"):
            # 参考 GlobalAttention.forward：先 QK-Norm（沿 d_k）再 RoPE
            if return_qk_max:
                _o, _hm = CLI._attention_qk_norm(
                    xn, L["wq"], L["wk"], L["wv"], L["wo"], L["qn"], L["kn"],
                    _c, _s, _g_rd, n_q, n_kv_attn,
                    causal=(am is None), lowmem=_lowmem, flash=_flash,
                    attn_mask=am, return_attn_max=True)
                if _hm is not None:
                    qk_layers[Li] = _hm
                return _o
            return CLI._attention_qk_norm(
                xn, L["wq"], L["wk"], L["wv"], L["wo"], L["qn"], L["kn"],
                _c, _s, _g_rd, n_q, n_kv_attn,
                causal=(am is None), lowmem=_lowmem, flash=_flash, attn_mask=am)
        if return_qk_max:
            _o, _hm = V.attention_orv(
                xn, L["wq"], L["wk"], L["wv"], L["wo"], _c, _s,
                _g_rd, n_q, n_kv_attn, causal=(am is None), attn_mask=am,
                lowmem=_lowmem, flash=_flash, return_attn_max=True)
            if _hm is not None:
                qk_layers[Li] = _hm
            return _o
        return V.attention_orv(xn, L["wq"], L["wk"], L["wv"], L["wo"], _c, _s,
                               _g_rd, n_q, n_kv_attn,
                               causal=(am is None), attn_mask=am,
                               lowmem=_lowmem, flash=_flash)

    def _mlp_half(h, Li, L):
        hn = V.rmsnorm_orv(h, L["ln2"]).reshape(B * Tlen, d)
        _bal = cfg.get("moe_balance", "sign")
        _bias = None
        if moe_state is not None:
            _bias = (moe_state.get("bias") or {}).get(Li)
        if _bal == "quantile":
            # K3 QB：sigmoid 亲和度 + 选中集合内重归一化；b 只影响选择（参考 ①②③）
            eids, gates, _s = CLI._route_quantile(hn, L["router"], int(top_k), _bias)
            if moe_state is not None:
                _sv = _s.to_numpy() if hasattr(_s, "to_numpy") else _s
                moe_state.setdefault("scores", {})[Li] = np.asarray(_sv, np.float32)
            if int(top_k) == 1:
                mo = MOE.moe_dispatch_orv(hn, eids[:, 0], gates[:, 0],
                                          L["W1"], L["W2"], L["W3"])
            else:
                mo = MOE.moe_topk_orv(hn, eids, gates, L["W1"], L["W2"], L["W3"])
        elif int(top_k) == 1 and _bias is None:
            eids, g, _s = MOE.route_top1(hn, L["router"])
            mo = MOE.moe_dispatch_orv(hn, eids, g, L["W1"], L["W2"], L["W3"])
        else:
            # sign/aux-free：全专家 softmax；bias 只影响选择，门控用原始亲和度（PyT MoEv3）
            eids, gates, _s = MOE.route_topk(hn, L["router"], int(top_k), _bias)
            if int(top_k) == 1:
                mo = MOE.moe_dispatch_orv(hn, eids[:, 0], gates[:, 0],
                                          L["W1"], L["W2"], L["W3"])
            else:
                mo = MOE.moe_topk_orv(hn, eids, gates, L["W1"], L["W2"], L["W3"])
        # 记录本步使用率（sign/aux-free 的 bias 更新用；每步开头清一次）
        if _bal != "quantile" and moe_state is not None:
            _E_ = int(L["router"].shape[0])
            moe_state.setdefault("usage", {})[Li] = MB.usage_from_eids(
                eids, int(hn.shape[0]), _E_)
        # 参考 MoEv3.forward：routed 聚合 → post_norm → (+ 共享专家)，顺序不能反
        if cfg.get("moe_post_norm"):
            mo = V.rmsnorm_orv(mo, L["post_norm"])
        if shared:
            mo = mo + V.situ_glu_orv(hn, L["S1"], L["S2"], L["S3"])
        # ★ MoE 辅助项（系数为 0 时这段完全跳过 ⇒ 与以前逐位相同）
        if include_aux and (_aux_z or _aux_a):
            _E = int(L["router"].shape[0])
            _N = int(hn.shape[0])
            _lg = (hn @ L["router"].transpose(0, 1)) if _aux_z else None
            _nt = MB.aux_terms(_lg, _s, eids, _E, int(top_k), _N,
                               z_coef=_aux_z, aux_coef=_aux_a)
            # Round 34: checkpoint path must not add forward-detached aux terms to the
            # outer loss graph (their gradient is recomputed inside the checkpoint bw).
            _actx = getattr(CLI, "_CKPT_AUX_CTX", None)
            if _actx is not None and _actx.get("mode") == "fwd_detach":
                aux_terms.extend([_t.detach() for _t in _nt])
            elif _actx is not None and _actx.get("mode") == "recompute":
                _actx["capture"].extend(_nt)
            else:
                aux_terms.extend(_nt)
        return mo.reshape(B, Tlen, d)

    _ar_legacy = os.environ.get("TG_ATTNRES_CKPT_LEGACY", "").strip().lower() in ("1", "true", "on", "yes")
    if cfg.get("attn_res") and use_ckpt and not _ar_legacy:
        # ★ 2026-12-04（3B 断崖修复）：残差数学（block_attn_res）**必须在 checkpoint 内**。
        #   旧实现把 res 数学放在 AR.run_attn_res_layers 外层，重算只覆盖 attn/mlp 本体
        #   ⇒ 整栈残差图保留（O(L²)）。实测 4090 48GB / 50L：42.69 GiB / 2.56 s → 35.91 / 0.55。
        #   新实现：attn 半段 = res + attn（一个 checkpoint，输入 partial + 已完成 blocks）；
        #           mlp 半段 = res + mlp（另一个 checkpoint，输入 new_partial + blocks）。
        AR = CLI._attnres_module()
        _bs = int(cfg.get("attn_res_block", 4) or 4)
        _blocks = []
        for Li, L in enumerate(P["layers"]):
            kind = kinds[Li]
            counts["csa" if kind == "csa" else "global"] += 1
            _do_ckpt = use_ckpt and (_ckpt_lim <= 0 or Li < _ckpt_lim)

            def _f_attn(partial, *blk, Li=Li, L=L, kind=kind):
                h = AR.block_attn_res_cat(list(blk), partial,
                                           L["res_w_attn"], L["res_gn_attn"])
                return partial + _attn_half(h, Li, L, kind)

            xs = (x,) + tuple(_blocks)
            newp = (CLI._checkpoint_layer_multi(_f_attn, xs) if _do_ckpt
                    else _f_attn(*xs))
            if (Li + 1) % _bs == 0:
                _blocks.append(newp)

            def _f_mlp(newp, *blk, Li=Li, L=L):
                h = AR.block_attn_res_cat(list(blk), newp,
                                           L["res_w_mlp"], L["res_gn_mlp"])
                return _mlp_half(h, Li, L)

            xs2 = (newp,) + tuple(_blocks)
            m = (CLI._checkpoint_layer_multi(_f_mlp, xs2) if _do_ckpt
                 else _f_mlp(*xs2))
            x = newp + m
    elif cfg.get("attn_res"):
        # 旧路径：res 数学在 checkpoint 外（小模型上更快：24L 0.46s vs 新路径 0.59s）；
        # 大模型会保留整栈残差图（O(L²)），仅在小模型或 TG_ATTNRES_CKPT_LEGACY=1 时使用。
        AR = CLI._attnres_module()
        _bs = int(cfg.get("attn_res_block", 4) or 4)
        _layers = []
        _ares = []
        _mres = []
        for Li, L in enumerate(P["layers"]):
            kind = kinds[Li]
            counts["csa" if kind == "csa" else "global"] += 1
            _do_ckpt = use_ckpt and (_ckpt_lim <= 0 or Li < _ckpt_lim)

            def _a(x, Li=Li, L=L, kind=kind, _c=_do_ckpt):
                fn = lambda t: _attn_half(t, Li, L, kind)      # noqa: E731
                return CLI._checkpoint_layer(fn, x) if _c else fn(x)

            def _m(h, Li=Li, L=L, _c=_do_ckpt):
                fn = lambda t: _mlp_half(t, Li, L)             # noqa: E731
                return CLI._checkpoint_layer(fn, h) if _c else fn(h)

            _layers.append((_a, _m))
            _ares.append((L["res_w_attn"], L["res_gn_attn"]))
            _mres.append((L["res_w_mlp"], L["res_gn_mlp"]))
        x = AR.run_attn_res_layers(x, _layers, _ares, _mres, block_size=_bs)
    else:
        for Li, L in enumerate(P["layers"]):
            kind = kinds[Li]
            # 计数放在循环里做一次（重算会再跑一遍层体，不能在里面计数，否则翻倍）
            counts["csa" if kind == "csa" else "global"] += 1
            _do_ckpt = use_ckpt and (_ckpt_lim <= 0 or Li < _ckpt_lim)

            def _layer(x, Li=Li, L=L, kind=kind, _c=_do_ckpt):
                h = x + _attn_half(x, Li, L, kind)
                return h + _mlp_half(h, Li, L)

            x = CLI._checkpoint_layer(_layer, x) if _do_ckpt else _layer(x)

    xh = V.rmsnorm_orv(x, P["ln_f"])[:, :Tlen - 1, :].reshape(B * (Tlen - 1), d)
    target = np.ascontiguousarray(labels[:, 1:]).reshape(-1)
    # ★ 2026-11-21：head+CE 可选分块（`--ce-chunk` / `TG_CE_CHUNK`）。
    #   默认 0 ⇒ 走下面这两行**原样不动**，与引入开关之前逐位一致。
    _cc = _ce_chunk_rows(ce_chunk)
    if _cc and _cc < int(xh.shape[0]):
        loss = _chunked_ce(xh, target, P["head"], _cc)
    else:
        logits = xh @ P["head"].transpose(0, 1)
        loss = T.functional.cross_entropy(logits, target, ignore_index=IGNORE_INDEX)
    _aux_val = 0.0
    if aux_terms:                      # 只有系数非 0 时才会有内容
        _acc = aux_terms[0]
        for _t in aux_terms[1:]:
            _acc = _acc + _t
        loss = loss + _acc
        try:
            _aux_val = _scalar(_acc)
        except Exception:              # noqa: BLE001 - 纯日志用，取不到就留 0
            _aux_val = float("nan")
    meta = {"counts": counts, "n_csa": n_csa, "n_global": len(kinds) - n_csa,
            "aux": _aux_val,
            "n_valid": int((target != IGNORE_INDEX).sum())}
    if return_qk_max:
        _qk = np.zeros((len(P["layers"]), int(n_q)), np.float32)
        for _li, _hm in qk_layers.items():
            _hm = np.asarray(_hm, np.float32).reshape(-1)
            _n = min(int(_hm.size), int(n_q))
            _qk[_li, :_n] = _hm[:_n]
        meta["qk_max"] = _qk
    return loss, meta


def eval_val_batches(P, cfg, kinds, cos, sin, batches,
                     top_k=2, shared=True, use_seg=True, ce_chunk=0):
    """在给定 [(ids, labels, seg), ...] 上算验证 CE（**不含** aux/z-loss）。

    与 PyTorch `Trainer.validate` 同口径：每个 batch 单独算 token-mean CE，
    最后对 **batch 取算术平均**（不是 token 加权）。返回 (mean_loss, n_batches, per_batch)。
    """
    vals = []
    with T.no_grad():
        for ids, labels, seg in batches:
            loss, _meta = forward_loss(
                P, cfg, kinds, cos, sin, ids, labels, seg,
                top_k=top_k, shared=shared, use_seg=use_seg, ce_chunk=ce_chunk,
                moe_state=None, return_qk_max=False, include_aux=False)
            vals.append(_scalar(loss))
    if not vals:
        return float("nan"), 0, []
    return float(sum(vals) / float(len(vals))), len(vals), vals


# ═════════════════════════════════════════════════════════════════════════
# 存档 / 续训
# ═════════════════════════════════════════════════════════════════════════
def save_run(out_root, step, corpus, P, opt, sched, state_extra=None, extra_meta=None,
             single_tg=False, optimizer_half=True):
    """写一个完整 checkpoint（`params/` + `opt/` + `train_state.json` + `meta.json`）。"""
    d = ckpt.checkpoint_dir(out_root, step)
    os.makedirs(d, exist_ok=True)
    npar = save_params(os.path.join(d, "params"), P)
    save_optimizer(os.path.join(d, "opt"), opt, half=bool(optimizer_half))
    st = {
        "schema": SCHEMA,
        "step": int(step),
        "kind": "ckpt",
        "data": corpus.state_dict(),
        "schedule_state": sched.state_dict() if sched is not None else None,
        "optimizer_t": int(getattr(opt, "t", 0)),
    }
    if state_extra:
        st.update(state_extra)
    with open(os.path.join(d, "train_state.json"), "w", encoding="utf-8") as f:
        json.dump(st, f, ensure_ascii=False, indent=1)
    meta = {"step": int(step), "kind": "ckpt", "tensors": int(npar),
            "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    if extra_meta:
        meta.update(extra_meta)
    with open(os.path.join(d, ckpt.CKPT_META), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    if single_tg:
        # 额外打成一个单文件 `.TG`（safe OBJ，无 pickle）：out_root/step_%06d.tg
        from tgai_go.train import tg_archive as _tga
        tgp = os.path.join(out_root, "step_%06d.tg" % int(step))
        _tga.tg_pack_checkpoint(tgp, d, metadata={"step": int(step),
                                                  "kind": "v3_ckpt"})
        print("[ckpt] single-file TG -> %s (%.1f MB)"
              % (tgp, os.path.getsize(tgp) / 1e6), flush=True)
    return d


def resolve_resume(path):
    """`--resume` 可以是具体 checkpoint 目录，也可以是 `--out` 根目录（取最新的）。"""
    path = os.path.abspath(os.path.expanduser(str(path)))
    if os.path.isfile(path) and path.lower().endswith(".tg"):
        # 单文件 `.TG` checkpoint（tg_pack_checkpoint 产物）→ 解到临时目录后按目录读
        from tgai_go.train import tg_archive as _tga
        td = tempfile.mkdtemp(prefix="tg_resume_")
        _tga.tg_load_checkpoint(path, out_dir=td)
        print("[resume] unpacked single-file TG -> %s" % td, flush=True)
        return td
    if os.path.isfile(os.path.join(path, "train_state.json")):
        return path
    cks = ckpt.list_checkpoints(path)
    if not cks:
        raise SystemExit("--resume %s 下没有任何 checkpoint（要找 meta.json + train_state.json）。"
                         "修法：指到 step_000030 这种具体目录，或指 --out 根目录" % (path,))
    return cks[-1][1]


def _close(a, b, rel=1e-12):
    """浮点"相等"：给 LR / eta_min 用相对容差，避免 3e-05 与 2.9999999999999997e-05 误报。"""
    a, b = float(a), float(b)
    if a == b:
        return True
    return abs(a - b) <= rel * max(1.0, abs(a), abs(b))


def check_resume_state(st, cfg, sched_cfg, seed):
    """续训前校验：模型配置 / 随机种子 / LR 计划必须一致（否则曲线必然漂）。"""
    if int(st.get("schema", -1)) != SCHEMA:
        raise SystemExit("checkpoint schema=%r，本版本要求 %d。修法：用同版本代码续训"
                         % (st.get("schema"), SCHEMA))
    old = st.get("model")
    if old is not None:
        new = _jsonable(cfg)
        keys = set(old) | set(new)
        diff = [k for k in sorted(keys) if old.get(k) != new.get(k)]
        if diff:
            raise SystemExit(
                "模型配置与 checkpoint 不一致：%s。修法：续训要用同一套模型参数"
                % (", ".join("%s(%r->%r)" % (k, old.get(k), new.get(k)) for k in diff),))
    old_seed = st.get("seed")
    if old_seed is not None and int(old_seed) != int(seed):
        raise SystemExit("seed 不一致：checkpoint %s，本次 %s。"
                         "修法：数据顺序由 seed 决定，续训必须用同一个 seed"
                         "（不给 --seed 时会自动沿用 checkpoint 里的值）"
                         % (old_seed, seed))
    old_s = st.get("schedule") or {}
    diff = [k for k in ("base_lr", "eta_min", "warmup_steps", "t_max",
                        "total_steps", "min_lr_ratio")
            if k in old_s and not _close(old_s[k], sched_cfg[k])]
    if diff:
        raise SystemExit(
            "LR 计划和 checkpoint 不一致：%s。修法：① 续训用与原来相同的 "
            "--lr/--steps/--warmup-steps/--min-lr-ratio；② 确实要换计划就加 --reschedule"
            "（曲线会不连续，仅用于有意续训）"
            % (", ".join("%s(%r->%r)" % (k, old_s.get(k), sched_cfg[k]) for k in diff),))
    return True


# ═════════════════════════════════════════════════════════════════════════
# CLI
# ═════════════════════════════════════════════════════════════════════════
def build_arg_parser():
    ap = argparse.ArgumentParser(
        description="V3 真实预训练（真语料 + LR 调度 + 梯度裁剪 + checkpoint/续训）。"
                    "远端：python -m tgai_go.train.v3_pretrain --data <dir> ...")
    # ---- 模型（数值与 v3_train_cli 同名同义）----
    g = ap.add_argument_group("model")
    g.add_argument("--d", type=int, default=256)
    g.add_argument("--layers", type=int, default=4)
    g.add_argument("--E", type=int, default=4)
    g.add_argument("--n_q", type=int, default=4)
    g.add_argument("--d_ff", type=int, default=0, help="0 = 4*d（真 V3 是 2816）")
    g.add_argument("--vocab", type=int, default=96000,
                   help="词表大小，必须 > 分片里的最大 token id（真 V3 是 96000）")
    g.add_argument("--top_k", type=int, default=2)
    g.add_argument("--csa", "--attn-global-every", dest="csa", type=int, default=0,
                   metavar="N", help="真 V3 的 3:1 混合注意力（每 N 层 1 层 Global），0=关闭")
    g.add_argument("--no-shared", action="store_true", help="关闭共享专家")
    g.add_argument("--tie-embeddings", dest="tie_embeddings", action="store_true",
                   help="emb 与 head 共享同一个参数张量（参考 tie_embeddings=True）；"
                        "用于验 DP 重叠归约在 tied 下逐位正确")
    g.add_argument("--moe-balance", dest="moe_balance", default="sign",
                   choices=["sign", "quantile"],
                   help="专家平衡策略：sign=DeepSeek aux-free（默认，旧行为）；"
                        "quantile=K3 Quantile Balancing（sigmoid 亲和度 + 每步 bias 更新，"
                        "与参考实现的默认值一致）")
    g.add_argument("--pad-id", dest="pad_id", type=int, default=None, metavar="N",
                   help="padding token id（参考 pad_token_id=256；该行恒 0 且不给梯度）。"
                        "默认不启用")
    g.add_argument("--z-loss", dest="z_loss", type=float, default=None, metavar="COEF",
                   help="MoE router z-loss 系数（参考 moe_router_z_loss=1e-4）。"
                        "不给时读环境变量 ORV_Z_LOSS，再默认 0")
    g.add_argument("--aux-alpha", dest="aux_alpha", type=float, default=None, metavar="COEF",
                   help="MoE 互补序列均衡 aux 系数（参考 moe_aux_alpha=1e-4）。"
                        "不给时读环境变量 ORV_AUX_BAL，再默认 0")
    g.add_argument("--moe-bias-lr", dest="moe_bias_lr", type=float, default=None, metavar="GAMMA",
                   help="sign/aux-free 平衡的偏置更新步长（参考 moe_bias_lr=1e-3；"
                        "不给则默认 1e-3，不写入 cfg）")
    g.add_argument("--qk-clip-tau", dest="qk_clip_tau", type=float, default=0.0, metavar="TAU",
                   help="QK-Clip 阈值 τ（参考 qk_clip_tau=100.0；0=关闭，默认保持旧行为）")
    g.add_argument("--qk-clip-alpha", dest="qk_clip_alpha", type=float, default=0.5, metavar="A",
                   help="QK-Clip 的 Q/K 分配指数 α（参考 0.5：Q×γ^α，K×γ^(1−α)）")
    g.add_argument("--qk-telemetry-every", dest="qk_telemetry_every", type=int, default=1,
                   metavar="N", help="QKmax 遥测采样间隔（参考生产=4；仅 τ>0 时生效）")
    g.add_argument("--attn-res", dest="attn_res", action="store_true",
                   help="打开 BlockAttnRes 四段式层循环（参考 attn_res_enabled=True，"
                        "默认关；打开后 loss 曲线才与真 V3 同构）")
    g.add_argument("--attn-res-block", dest="attn_res_block", type=int, default=4,
                   metavar="N", help="AttnRes 的块大小（参考 attn_res_block=4）")
    g.add_argument("--moe-post-norm", dest="moe_post_norm", action="store_true",
                   help="routed 聚合后、共享专家前做 RMSNorm（参考 moe_post_norm=True）")
    g.add_argument("--qk-norm", dest="qk_norm", action="store_true",
                   help="Global 层 q/k 在 RoPE 前做 RMSNorm（参考 attn_qk_norm=True；"
                        "CSA 层内部默认已开）")
    g.add_argument("--preset", dest="preset", default="", choices=["", "save_v3_1_5b"],
                   help="V3 预设：save_v3_1_5b = PyTorch `preset('save_v3_1_5b')` 的 1.5B 生产配置"
                        "（只设模型架构/配置；--seq/--batch/--lr/--opt 等仍由 CLI 控制）")
    g.add_argument("--n-kv-heads", dest="n_kv_heads", type=int, default=None, metavar="N",
                   help="KV 头数（参考 config.n_kv_heads；0/缺省=等于 n_q 即 MHA；1=MQA）")
    g.add_argument("--csa-compress", dest="csa_compress", type=int, default=None, metavar="C",
                   help="CSA 压缩率（参考 csa_compress=4；需 --csa>0）")
    g.add_argument("--csa-latent", dest="csa_latent", type=int, default=None, metavar="L",
                   help="CSA KV 潜在维度（参考 csa_latent=256；缺省 0=自动 max(64,d/4)）")
    g.add_argument("--csa-local-window", dest="csa_local_window", type=int, default=None,
                   metavar="W", help="CSA 局部精确窗口（参考 128；缺省 0=自动 max(32,8c)）")
    g.add_argument("--sliding-window", dest="sliding_window", type=int, default=None,
                   metavar="W", help="滑窗注意力窗口（参考 sliding_window=128；"
                                     "在参考实现里只作用于 GlobalAttention(is_global=False)，"
                                     "即 csa_compress=1/无 CSA 时的非全局层）")
    g.add_argument("--rope-theta", dest="rope_theta", type=float, default=None, metavar="TH",
                   help="RoPE 基线 θ（参考 rope_theta；CSA 缺省 500000，非 CSA 缺省 10000）")
    g.add_argument("--hetero-rope", dest="hetero_rope", action="store_true",
                   help="异构双轨 RoPE（全局层/局部层各用一套 θ 与 partial，参考 hetero_rope=True）")
    g.add_argument("--rope-theta-global", dest="rope_theta_global", type=float, default=None,
                   metavar="TH", help="hetero 全局层 θ（参考 rope_theta_global；V3 1.5B=160000）")
    g.add_argument("--rope-theta-local", dest="rope_theta_local", type=float, default=None,
                   metavar="TH", help="hetero 局部层 θ（参考 rope_theta_local=10000）")
    g.add_argument("--partial-rotary-global", dest="partial_rotary_global", type=float,
                   default=None, metavar="P",
                   help="hetero 全局层旋转比例（参考 partial_rotary_global=0.25）")
    g.add_argument("--partial-rotary-local", dest="partial_rotary_local", type=float,
                   default=None, metavar="P",
                   help="hetero 局部层旋转比例（参考 partial_rotary_local=1.0）")
    g.add_argument("--max-seq", dest="max_seq", type=int, default=None, metavar="N",
                   help="模型最大序列长度（参考 max_seq_len；V3 1.5B=2048）")
    # ---- 数据 ----
    g = ap.add_argument_group("data")
    g.add_argument("--data", nargs="+", required=True,
                   help="分片目录 / 通配符 / 单文件（.npz/.npy/.bin 混排也行）")
    g.add_argument("--seq", type=int, default=256)
    g.add_argument("--bin-dtype", default=None, choices=sorted(_BIN_DTYPES),
                   help="裸 .bin 的 dtype（**必须显式**，猜错不会报错）")
    g.add_argument("--no-seg", action="store_true",
                   help="忽略 seg_id（纯因果、不分段）。只用于对照实验，生产不要开")
    # ---- 训练 ----
    g = ap.add_argument_group("train")
    g.add_argument("--steps", type=int, default=100,
                   help="训练到第几步（同时也是 LR 余弦的 horizon）")
    g.add_argument("--stop-at", type=int, default=0,
                   help="跑到第几步就停（0 = 用 --steps）。制造中断用：--steps 60 --stop-at 30")
    g.add_argument("--batch", type=int, default=1,
                   help="每微步（micro-batch）几条序列（真 V3 用 --accum 累积）")
    g.add_argument("--accum", type=int, default=1, metavar="N",
                   help="梯度累积 micro-batches 数：每优化器步做 N 次 forward+backward"
                        "（每次 loss 乘 1/N），然后统一 clip/step/update_moe_bias/QK-Clip；"
                        "参考 PyTorch --accum（V3 生产=48）；默认 1")
    g.add_argument("--lr", type=float, default=3e-4)
    g.add_argument("--min-lr-ratio", type=float, default=0.1,
                   help="eta_min = lr * ratio（参考实现默认 0.1）")
    g.add_argument("--warmup-steps", type=int, default=0,
                   help=">0 时用这个步数；=0 时用 --warmup-ratio 乘 --steps")
    g.add_argument("--warmup-ratio", type=float, default=0.01)
    g.add_argument("--wd", type=float, default=0.1, help="AdamW weight decay（参考实现 0.1）")
    g.add_argument("--opt", default="adamw",
                   choices=["adamw", "muon", "fp16mom", "adafactor", "int8", "int8gpu",
                            "int8offload", "int8sqrt"],
                   help="优化器。状态显存（每参数）：adamw 8B / muon(fp16 动量) 2B / fp16mom 4B "
                        "/ adafactor 因子化 O(n+m) / int8 约 1-2B / int8gpu 2.1-3.1B（GPU 侧）"
                        "/ int8offload 2.125B（状态放主机内存，单卡大模型用）。"
                        "muon = PyTorch optim_v3 语义的 Muon+AdamW 混合（2D 隐藏权重走 Muon，"
                        "embed/head/norm/conv 等走 AdamW）。状态存档/续训支持 "
                        "adamw/fp16mom/muon/adafactor；int8* 量化路径仍明确拒绝续训")
    g.add_argument("--opt-chunk-mb", dest="opt_chunk_mb", type=int, default=256,
                   help="--opt int8offload 每步流式搬运的 chunk 大小（MiB，默认 256）。"
                        "越大 PCIe 往返次数越少，但 GPU 侧临时状态缓冲区越大")
    g.add_argument("--opt-state", dest="opt_state", default=None,
                   choices=["fp16", "bf16", "fp32"],
                   help="--opt fp16mom 的动量存储精度。实测 fp16 会让 Adam 的二阶动量 v"
                        "（常 1e-8 量级，fp16 最小正规数 6.1e-5）下溢成 0，"
                        "第 2 步 loss 就从 11.7 炸到 135；bf16 指数范围与 fp32 相同不会下溢，"
                        "V100 上可用（存储 bf16、计算 fp32）")
    g.add_argument("--amp", default="off", choices=["off", "gemm", "mlp", "both", "tf32"],
                   help="混合精度。gemm=仅 GEMM 输入 fp16（参数/激活/梯度仍 fp32）；"
                        "mlp=MLP 内激活存 fp16（省带宽，带梯度缩放）；both=两者都开；"
                        "tf32=只把 cuBLAS 切到 TF32 math mode（tensor core，**0 次 cast "
                        "发射**，Ampere+ 才有）。"
                        "★ 实测：V100 上 fp16 张量核峰值 125 TFLOPS vs fp32 15.7，"
                        "但小配置下 cast 开销可能盖过收益，必须在目标配置上实测。"
                        "★ 2026-11-21（5090/seq512/12L）：`gemm` 要付 985 次 cast 发射"
                        "（11.6 ms/步）⇒ 比 off 慢 6%%；`tf32` 没有 cast ⇒ 比 off 快 2~3%%。")
    g.add_argument("--amp-no-cache", dest="amp_no_cache", action="store_true",
                   help="AMP 时不启用 fp16 权重影子缓存。1.5B 模型影子要 3 GB，"
                        "开 --amp gemm 可能 OOM；关掉则每次重新 cast（慢一点但省 3 GB）。")
    g.add_argument("--muon-lr", "--lr-muon", dest="muon_lr", type=float, default=0.02,
                   help="Muon 组学习率（默认 0.02；--lr-muon 为 PyTorch 同名别名；用 --opt muon 时生效）")
    g.add_argument("--muon-momentum", "--momentum", dest="muon_momentum", type=float,
                   default=0.95, help="Muon 动量（PyTorch 生产参数名 --momentum）")
    g.add_argument("--muon-fp16-mom", action="store_true", default=True,
                   help="Muon 动量存 fp16（默认开，每参数 2B；关掉则 fp32 动量）")
    g.add_argument("--muon-fp32-mom", dest="muon_fp16_mom", action="store_false",
                   help="Muon 动量存 fp32（更准，但每参数 4B）")
    g.add_argument("--muon-state-dtype", dest="muon_state_dtype", default=None,
                   choices=["fp32", "fp16"],
                   help="Muon 动量存储精度（PyTorch --muon-state-dtype；覆盖 --muon-fp16/--muon-fp32-mom）")
    g.add_argument("--muon-adjust", dest="muon_adjust", default="match_rms_adamw",
                   choices=["match_rms_adamw", "original", "none"],
                   help="Muon 形状缩放（PyTorch adjust_mode；默认 match_rms_adamw=0.2*sqrt(max(n,m))）")
    g.add_argument("--ns-steps", dest="ns_steps", type=int, default=5,
                   help="Muon Newton-Schulz 步数（默认 5）")
    g.add_argument("--ns-dtype", dest="ns_dtype", default="fp32",
                   choices=["fp32", "fp16"],
                   help="Newton-Schulz 迭代精度（PyTorch 生产用 fp16；ORV 支持 fp32 / fp16，"
                        "fp16 仅在 CUDA 上生效，CPU 退回 fp32，与 PyTorch 一致）")
    g.add_argument("--muon-beta1", dest="muon_beta1", type=float, default=0.9,
                   help="--opt muon 的 AdamW 组 beta1（PyTorch 默认 0.9）")
    g.add_argument("--muon-beta2", dest="muon_beta2", type=float, default=0.95,
                   help="--opt muon 的 AdamW 组 beta2（PyTorch build_optimizers 默认 0.95）")
    g.add_argument("--beta1", type=float, default=0.9)
    g.add_argument("--beta2", type=float, default=0.999)
    g.add_argument("--eps", type=float, default=1e-8)
    g.add_argument("--grad-clip", type=float, default=1.0, help="<=0 关闭裁剪")
    g.add_argument("--ce-chunk", type=int, default=0, dest="ce_chunk",
                   help="head+CE 分块的行数（0 = 不分块，与以前逐位一致）。"
                        "每块过 `_checkpoint_layer` ⇒ 峰值只留 1 块的 logits"
                        "（seq2048 整块是 2047x96000x4B ≈ 786 MB）。"
                        "数值已验证：chunk=64/128/256 的 gnorm d ≤ 5.7e-06、loss d ≤ 6.7e-06。"
                        "注意：`_checkpoint_layer` 的多次并列调用 bug 修好后才可用"
                        "（2026-11-21 修复；修之前它会丢 k-1 份梯度）。"
                        "也认环境变量 TG_CE_CHUNK。")
    g.add_argument("--seed", type=int, default=None,
                   help="不给则 42；续训时自动沿用 checkpoint 里的 seed")
    g.add_argument("--policy", default=None,
                   choices=["standard", "speed", "extreme", "memory"],
                   help="ORV 执行档位（显存/速度取舍，见 T.set_policy）")
    g.add_argument("--fp16-gemm", action="store_true",
                   help="打开 fp16 GEMM（V100 实测慢 16.7%% 且多占 3GB，仅复现用）")
    g.add_argument("--log-every", type=int, default=10)
    # ---- 可观测性：验证 / BPB / 6σ 尖峰告警（对齐 PyTorch train_v3）----
    g.add_argument("--val-data", nargs="+", default=None,
                   help="验证集分片（目录/文件/通配符，格式同 --data）。"
                        "--val-every>0 时必须提供（PyT 在缺省时会回退训练集；"
                        "ORV 明确拒绝，避免把训练集当验证集）")
    g.add_argument("--val-every", type=int, default=0, metavar="N",
                   help="每 N 个 optimizer step 做一次验证（默认 0=关闭；"
                        "生产参考值 1000，触发点=(step+1)%%N==0）")
    g.add_argument("--val-batches", type=int, default=32, metavar="N",
                   help="每次验证取多少个 batch（batch 大小 = --batch micro-batch；"
                        "每个 batch 算 token-mean CE，最终对 batch 取算术平均，"
                        "对齐 PyT Trainer.validate）")
    g.add_argument("--bytes-per-token", type=float, default=3.5035, metavar="B",
                   help="语料 bytes/token；BPB = loss_nat / (bytes_per_token * ln2)"
                        "（PyT 默认 3.5035；生产 V3 1.5B 传 4.7363）")
    g.add_argument("--spike-window", type=int, default=128, metavar="N",
                   help="尖峰检测滚动窗口（PyT 默认 128；窗口至少 20 个样本才开始判定）")
    g.add_argument("--spike-sigma", type=float, default=6.0, metavar="S",
                   help="尖峰阈值 z > sigma（PyT OLMo-core 口径：前 window-1 个 loss 的"
                        "总体均值/总体标准差；默认 6.0）")
    g.add_argument("--on-spike", default="warn", choices=["warn", "abort"],
                   help="检测到尖峰的动作：warn=只告警继续（PyT 生产用法）；"
                        "abort=记录后中止并落盘现场（ORV 未实现 PyT 的 rollback）")
    g.add_argument("--dp", type=int, default=0, metavar="N",
                   help="数据并行 world 大小（0 = 读 TGAI_DP_WORLD，默认 1 = 单卡）。"
                        "rank 仍由 TGAI_DP_RANK 指定，且每个进程必须只看见一张卡"
                        "（CUDA_VISIBLE_DEVICES=0 / 1）。归约后端由 TG_DP_BACKEND="
                        "host|nccl|auto 选（默认 host）。world=1 时本开关无任何影响")
    # ---- 存档 ----
    g = ap.add_argument_group("checkpoint")
    g.add_argument("--out", default=None,
                   help="checkpoint 根目录（写 step_%%06d 子目录）；不给则只训练不存档")
    g.add_argument("--ckpt-every", type=int, default=0, help="每 N 步存一次（0=只在结束时存）")
    g.add_argument("--keep", type=int, default=2, help="只保留最近 K 个 checkpoint")
    g.add_argument("--ckpt-single-tg", dest="ckpt_single_tg", action="store_true",
                   help="每个 checkpoint 额外打一个单文件 .TG（out_root/step_%%06d.tg，safe OBJ）")
    g.add_argument("--resume", default=None,
                   help="checkpoint 目录（或 --out 根目录，取最新的）")
    g.add_argument("--allow-lossy-int8", dest="allow_lossy_int8",
                   action="store_true",
                   help="允许 --opt int8gpu 这条**实测会发散**的有损路径（仅供实验）")
    g.add_argument("--no-final-save", action="store_true", help="结束时不再存（大模型省盘）")
    g.add_argument("--grad-ckpt", dest="grad_ckpt", action="store_true",
                   help="梯度重算：每层前向不建图、反向重跑（省激活显存，多花约一层的前向时间）")
    g.add_argument("--grad-ckpt-layers", dest="grad_ckpt_layers", type=int, default=0,
                   metavar="N",
                   help="只对**前 N 层**做梯度重算（0 或负数 = 全部层，配合 --grad-ckpt）。"
                        "档位含义：N 越小越省算力、省显存越少；显存还够就把它调小换速度")
    g.add_argument("--bf16-act", dest="bf16_act", action="store_true",
                   help="把**大激活**存成 bf16（省约一半激活显存），反向时临时升回 fp32。"
                        "⚠ 数值代价：往返相对误差上界 2^-9≈1.95e-3（实测末步 loss 偏差 -0.027%%）。"
                        "⚠ 全有或全无：若消费方在前向就抓住 fp32 缓冲，内存反而可能涨 —— "
                        "务必用 pool_stats()/pool_dump_live() 确认峰值真的降了再采用")
    g.add_argument("--bf16-act-min", dest="bf16_act_min", type=int, default=262144,
                   metavar="ELEMS",
                   help="启用 --bf16-act 的元素数下限（默认 262144 = 1 MiB fp32），"
                        "太小的张量多一次转换内核反而亏")
    g.add_argument("--reschedule", action="store_true",
                   help="允许续训时改 LR 计划（默认严格校验一致）")
    # ---- 其它 ----
    ap.add_argument("--json-out", default=None, help="把 RESULT 额外写到这个 json")
    ap.add_argument("--dry-run", action="store_true",
                    help="只探测数据 + 建模型 + 打印统计，不训练")
    return ap


def _sched_cfg(a, steps):
    """LR 计划配置（PyTorch `optim_v3.cosine_schedule` 口径）。

    `total_steps` 是整个训练 horizon；`warmup_steps` 不截断（warmup ≥ total 时
    全程线性 warmup，与 PyTorch 的 `if step < warmup_steps` 分支一致）。
    `t_max`/`horizon` 仅保留给旧 checkpoint 校验/日志兼容；新训练用
    `CosineDecayLR(total_steps, warmup_steps, min_lr_ratio)`，不再是 torch
    CosineAnnealingLR 语义（后者第 0 步 lr=0 且 T_max 后会回升）。
    """
    steps = int(steps)
    warmup = int(a.warmup_steps) if int(a.warmup_steps) > 0 else \
        int(round(float(a.warmup_ratio) * steps))
    warmup = max(0, int(warmup))
    return {"base_lr": float(a.lr), "eta_min": float(a.lr) * float(a.min_lr_ratio),
            "warmup_steps": int(warmup), "total_steps": steps,
            "min_lr_ratio": float(a.min_lr_ratio),
            "t_max": int(max(1, steps - warmup)), "horizon": steps}


def _gpu_query_index():
    """`_vram_peak` 该看哪张卡：CUDA_VISIBLE_DEVICES 的第一个。

    ★ 为什么必须这么改（2026-11-21）：`nvidia-smi --query-gpu=memory.used` 会按
    PCI 顺序列出**所有**卡，旧代码取 `splitlines()[0]` ⇒ 双卡时 rank1 一直在报
    **rank0 那张卡**的显存。"每卡峰值显存"这一列会变成两次同一个数。
    解析失败就返回 None（退回旧行为：第一张）。
    """
    raw = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if not raw:
        return None
    first = raw.split(",")[0].strip()
    if not first:
        return None
    try:
        return int(first)
    except ValueError:
        # CUDA_VISIBLE_DEVICES 允许写 GPU UUID；此时无法用序号查询，退回第一张
        return None


def _nvidia_used_mib():
    idx = _gpu_query_index()
    cmd = ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
    if idx is not None:
        cmd.append("--id=%d" % int(idx))
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=5).stdout.strip()
        return int(out.splitlines()[0])
    except Exception:
        return None


def _vram_peak(stop, base, out):
    """后台采样 nvidia-smi 的显存峰值（池高水位之外的独立证据）。"""
    peak = base if base is not None else 0
    idx = _gpu_query_index()
    cmd = ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
    if idx is not None:
        cmd.append("--id=%d" % int(idx))
    while not stop.is_set():
        try:
            o = subprocess.run(cmd, capture_output=True, text=True,
                               timeout=5).stdout.strip()
            peak = max(peak, int(o.splitlines()[0]))
        except Exception:
            pass
        time.sleep(0.2)
    out["peak_mib"] = peak


def _expand_cfg(a):
    cfg = dict(d=a.d, d_ff=(a.d_ff or 4 * a.d), E=a.E, layers=a.layers,
               n_q=a.n_q, n_kv=2, vocab=a.vocab, seq=a.seq)
    if getattr(a, "tie_embeddings", False):
        # emb 与 head 共享**同一个张量**（与 `v3_train_cli --tie-embeddings` 同义）。
        # ★ 数据并行重叠归约必须在 tied 下和「反向结束后一次性归约」逐位一致：
        #   这个开关就是用来做那条对拍的（见 dp_overlap 模块文档的 tied 一节）。
        cfg["tie"] = True
    cfg["top_k"] = int(getattr(a, "top_k", 2) or 2)
    if getattr(a, "moe_balance", None):
        cfg["moe_balance"] = str(a.moe_balance)
    for _k, _attr in (("moe_router_z_loss", "z_loss"),
                      ("moe_aux_alpha", "aux_alpha"),
                      ("moe_bias_lr", "moe_bias_lr")):
        _v = getattr(a, _attr, None)
        if _v is not None:
            _fv = float(_v)
            if not np.isfinite(_fv) or _fv < 0:
                raise SystemExit("%s 必须是非负有限数（实际 %r）" % (_k, _v))
            cfg[_k] = _fv
    _qk_tau = float(getattr(a, "qk_clip_tau", 0.0) or 0.0)
    if _qk_tau > 0:
        _qk_a = float(getattr(a, "qk_clip_alpha", 0.5))
        _qk_n = int(getattr(a, "qk_telemetry_every", 1) or 1)
        if not (_qk_a >= 0.0 and _qk_a <= 1.0):
            raise SystemExit("--qk-clip-alpha 必须在 [0,1]（实际 %r）" % (_qk_a,))
        if _qk_n < 1:
            raise SystemExit("--qk-telemetry-every 必须 >= 1（实际 %r）" % (_qk_n,))
        cfg["qk_clip_tau"] = _qk_tau
        cfg["qk_clip_alpha"] = _qk_a
        cfg["qk_telemetry_every"] = _qk_n
    if getattr(a, "pad_id", None) is not None:
        cfg["pad_id"] = int(a.pad_id)
    if getattr(a, "attn_res", False):
        cfg["attn_res"] = True
        cfg["attn_res_block"] = int(getattr(a, "attn_res_block", 4) or 4)
    if getattr(a, "moe_post_norm", False):
        cfg["moe_post_norm"] = True
    if getattr(a, "qk_norm", False):
        cfg["qk_norm"] = True
    if getattr(a, "grad_ckpt", False):
        # 梯度重算：用算力换显存（每层前向不建图，反向重跑）。
        # 原型实测梯度逐位等价；默认关闭，只有显式 --grad-ckpt 才开。
        cfg["grad_ckpt"] = True
        _nk = int(getattr(a, "grad_ckpt_layers", 0) or 0)
        if _nk > 0:
            # 只重算前 N 层：显存换速度的中间档（N>=层数 等价于全开）
            cfg["grad_ckpt_layers"] = _nk
    if int(a.csa) > 0:
        _kv = getattr(a, "n_kv_heads", None)
        n_kv_attn = int(a.n_q) if _kv in (None, 0) else int(_kv)
        if n_kv_attn <= 0 or n_kv_attn > int(a.n_q) or int(a.n_q) % n_kv_attn != 0:
            raise SystemExit("--n-kv-heads=%r 非法：必须为 0 或整除 n_q=%d"
                             % (_kv, int(a.n_q)))
        _cc = getattr(a, "csa_compress", None)
        _cl = getattr(a, "csa_latent", None)
        _cw = getattr(a, "csa_local_window", None)
        _rt = getattr(a, "rope_theta", None)
        cfg.update(csa=int(a.csa), n_kv_attn=n_kv_attn,
                   rope_theta=float(500000.0 if _rt is None else _rt),
                   csa_compress=int(4 if _cc is None else _cc),
                   csa_conv_kernel=3,
                   csa_local_window=int(0 if _cw is None else _cw))
        if _cl is not None:
            cfg["csa_latent"] = int(_cl)
    else:
        if getattr(a, "rope_theta", None) is not None:
            cfg["rope_theta"] = float(a.rope_theta)
    if bool(getattr(a, "hetero_rope", False)):
        _tl_v = getattr(a, "rope_theta_local", None)
        _tg_v = getattr(a, "rope_theta_global", None)
        _pl_v = getattr(a, "partial_rotary_local", None)
        _pg_v = getattr(a, "partial_rotary_global", None)
        _base = getattr(a, "rope_theta", None)
        _tl = float(10000.0 if _tl_v is None and _base is None else
                    (_base if _tl_v is None else _tl_v))
        _tg = float(5000000.0 if _tg_v is None else _tg_v)
        _pl = float(1.0 if _pl_v is None else _pl_v)
        _pg = float(0.25 if _pg_v is None else _pg_v)
        if _tl <= 0 or _tg <= 0:
            raise SystemExit("hetero-rope 的 θ 必须 > 0（local=%r global=%r）" % (_tl, _tg))
        if not (0.0 < _pl <= 1.0 and 0.0 < _pg <= 1.0):
            raise SystemExit("hetero-rope 的 partial 必须在 (0,1]（local=%r global=%r）"
                             % (_pl, _pg))
        _d_k = int(cfg["d"]) // int(cfg["n_q"])
        if V.rope_rot_dim(_d_k, _pl) % 2 or V.rope_rot_dim(_d_k, _pg) % 2:
            raise SystemExit("hetero-rope 旋转维数必须为偶数（d_k=%d）" % _d_k)
        cfg.update(hetero_rope=True, rope_theta=_tl, rope_partial=_pl,
                   rope_theta_local=_tl, rope_theta_global=_tg,
                   partial_rotary_local=_pl, partial_rotary_global=_pg)
    if getattr(a, "sliding_window", None) is not None:
        _sw = int(a.sliding_window)
        if _sw < 0:
            raise SystemExit("--sliding-window 必须 >= 0（实际 %d）" % _sw)
        cfg["sliding_window"] = _sw
    if getattr(a, "max_seq", None) is not None:
        _ms = int(a.max_seq)
        if _ms < 2:
            raise SystemExit("--max-seq 必须 >= 2（实际 %d）" % _ms)
        cfg["max_seq"] = _ms
    return cfg


def main(argv=None):
    if argv is None:
        import sys as _sys
        argv = list(_sys.argv[1:])
    else:
        argv = list(argv)
    _ap = build_arg_parser()
    a = _ap.parse_args(argv)
    if getattr(a, "preset", ""):
        apply_preset(a, a.preset, explicit=_explicit_cli_dests(_ap, argv))
    if int(a.steps) < 1:
        raise SystemExit("--steps 必须 >= 1")
    accum = int(a.accum)
    if accum < 1:
        raise SystemExit("--accum 必须 >= 1（实际 %d）" % accum)
    if int(a.val_every) < 0:
        raise SystemExit("--val-every 必须 >= 0（实际 %d）" % int(a.val_every))
    if int(a.val_every) > 0:
        if not a.val_data:
            raise SystemExit(
                "--val-every=%d 需要 --val-data（独立验证集分片）。"
                "PyTorch train_v3 缺省会把训练集当验证集并打警告；ORV 明确拒绝，"
                "避免验证指标虚报。修法：给 --val-data <验证集路径>"
                % int(a.val_every))
        if int(a.val_batches) < 1:
            raise SystemExit("--val-batches 必须 >= 1（实际 %d）" % int(a.val_batches))
    if float(a.bytes_per_token) <= 0.0:
        raise SystemExit("--bytes-per-token 必须 > 0（实际 %r）" % (a.bytes_per_token,))
    if int(a.spike_window) < 1:
        raise SystemExit("--spike-window 必须 >= 1（实际 %d）" % int(a.spike_window))
    if float(a.spike_sigma) < 0.0:
        raise SystemExit("--spike-sigma 必须 >= 0（实际 %r）" % (a.spike_sigma,))
    _opt_meta = {}
    if a.opt == "muon":
        _msd = getattr(a, "muon_state_dtype", None)
        if _msd is None:
            _msd = "fp16" if bool(a.muon_fp16_mom) else "fp32"
        a._muon_state_resolved = str(_msd).lower()
        _opt_meta = {"muon_adjust": str(a.muon_adjust),
                     "muon_ns_steps": int(a.ns_steps),
                     "muon_ns_dtype": str(a.ns_dtype).lower(),
                     "muon_state_dtype": str(a._muon_state_resolved),
                     "muon_betas": [float(a.muon_beta1), float(a.muon_beta2)]}
    if int(a.seq) < 2:
        raise SystemExit("--seq 必须 >= 2（shift 后至少要剩 1 个目标 token）")
    stop_step = int(a.stop_at) if int(a.stop_at) > 0 else int(a.steps)
    if stop_step > int(a.steps):
        raise SystemExit("--stop-at %d 超过 --steps %d。修法：--stop-at <= --steps"
                         "（--steps 是 LR horizon，--stop-at 只是提前收工）"
                         % (stop_step, int(a.steps)))
    if a.csa and (a.d // a.n_q) % 2 != 0:
        raise SystemExit("--csa 要求 d/n_q 为偶数：d=%d, n_q=%d ⇒ d_k=%d"
                         % (a.d, a.n_q, a.d // a.n_q))
    if a.csa and int(a.d // a.n_q) < 2:
        raise SystemExit("--csa 要求 d/n_q >= 2（d=%d, n_q=%d）" % (a.d, a.n_q))

    # ---- 续训目录 / seed 解析（都要在建语料之前定下来：数据顺序由 seed 决定）----
    resume_dir = resolve_resume(a.resume) if a.resume else None
    saved = None
    if resume_dir:
        with open(os.path.join(resume_dir, "train_state.json"), encoding="utf-8") as f:
            saved = json.load(f)
    seed = int(a.seed) if a.seed is not None else 42
    if a.seed is None and saved is not None and saved.get("seed") is not None:
        seed = int(saved["seed"])

    # ---- 数据（先探测：格式/规模/词表在占 GPU 之前就能判断）----
    paths = expand_data_paths(a.data)
    corpus = PackedCorpus(paths, seq=a.seq, seed=seed, bin_dtype=a.bin_dtype,
                          vocab=a.vocab)
    fmts = {}
    for info in corpus.infos:
        fmts[info.fmt] = fmts.get(info.fmt, 0) + 1
    print("[data] %d shards %s  seq=%d  windows=%d  tokens=%d  scan=%.2fs"
          % (corpus.n_shards, fmts, corpus.seq, corpus.total_windows,
             corpus.total_tokens, corpus.scan_sec), flush=True)
    print("[data] 1 epoch = %d windows = %d tokens; steps/epoch @B=%d = %d"
    % (corpus.total_windows, corpus.total_windows * corpus.seq, int(a.batch),
             corpus.total_windows // max(1, int(a.batch) * accum)), flush=True)
    print("[accum] micro_batch=%d × accum=%d = %d seq/opt-step (%d token/opt-step)"
          % (int(a.batch), accum, int(a.batch) * accum,
             int(a.batch) * accum * int(corpus.seq)), flush=True)
    if corpus.n_no_labels:
        print("[data] WARN %d shards have no 'labels' array -> labels=ids"
              " (doc-start tokens stay supervised)" % (corpus.n_no_labels,), flush=True)
    corpus.check_vocab()
    _val_corpus = None
    _val_total = 0
    if int(a.val_every) > 0:
        _val_paths = expand_data_paths(a.val_data)
        _val_corpus = PackedCorpus(_val_paths, seq=a.seq, seed=seed + 1,
                                   bin_dtype=a.bin_dtype, vocab=a.vocab, verbose=False)
        _val_corpus.check_vocab(verbose=False)
        _val_total = int(_val_corpus.total_windows)
        print("[val] shards=%d windows=%d tokens=%d batches/val=%d (micro_batch=%d) "
              "bytes/token=%.4f bpb_const=%.6f order=PyT order(epoch=999)"
              % (_val_corpus.n_shards, _val_total, _val_corpus.total_tokens,
                 int(a.val_batches), int(a.batch), float(a.bytes_per_token),
                 float(a.bytes_per_token) * math.log(2.0)), flush=True)
        if any(os.path.abspath(p) == os.path.abspath(_val_paths[0]) for p in paths):
            print("[val] WARN --val-data 与 --data 指向同一分片路径，验证=训练！", flush=True)

    # ---- 设备 ----
    T.set_default_device("cuda")
    if a.policy:
        T.set_policy(a.policy)
    if a.fp16_gemm:
        T._cuda().fp16_gemm = True
        print("[dev] rt.fp16_gemm=True (V100: slower + 3GB, reproduce only)", flush=True)
    rt = T._cuda()
    warn_no_tensor_core(rt=rt)      # cc<7.0（如 P100）上说清「本卡不适用」
    if getattr(a, "bf16_act", False):
        _st = T.bf16_act_store(True, int(getattr(a, "bf16_act_min", 262144)))
        print("[dev] bf16 激活存储已开（min_elems=%d）：激活按 bf16 存、计算仍在 fp32/fp16，"
              "省约一半激活显存；数值代价见 --bf16-act 的帮助" % _st["min_elems"], flush=True)      # cc<7.0（如 P100）上说清「本卡不适用」
    base_mib = _nvidia_used_mib()

    # ---- 模型 ----
    cfg = _expand_cfg(a)
    if cfg.get("max_seq") and int(a.seq) > int(cfg["max_seq"]):
        raise SystemExit("--seq %d 超过模型的 --max-seq %d。修法：--seq <= max_seq"
                         % (int(a.seq), int(cfg["max_seq"])))
    kinds = CLI.layer_kinds(cfg)
    n_csa = sum(1 for k in kinds if k == "csa")
    if n_csa:
        from tgai_go.train import v3_csa as _C
        cfg["_csa_mod"] = _C
    rng = np.random.default_rng(seed)
    t_build0 = _now()
    P = CLI.build(cfg, rng)                      # csa>0 时它会写回 cfg["csa_cfg"]
    params = CLI.params_of(P)
    nparam = int(sum(int(t.numel()) for t in params))
    print("[model] d=%d layers=%d E=%d d_ff=%d vocab=%d n_q=%d top_k=%d csa=%d "
          "(csa=%d global=%d) tensors=%d params=%.3fM build=%.2fs seed=%d"
          % (cfg["d"], cfg["layers"], cfg["E"], cfg["d_ff"], cfg["vocab"], cfg["n_q"],
             int(a.top_k), int(a.csa), n_csa, len(kinds) - n_csa, len(params),
             nparam / 1e6, _now() - t_build0, seed), flush=True)

    # ★ 诊断/对拍钩子：从 `save_params` 产物目录直接灌初值（不恢复优化器/step；同初值 step1 漂移用）。
    _init_params_dir = os.environ.get("TG_INIT_FROM_PARAMS")
    if _init_params_dir:
        _n_loaded = load_params(_init_params_dir, P)
        print("[init] TG_INIT_FROM_PARAMS -> loaded %d params from %s"
              % (_n_loaded, _init_params_dir), flush=True)

    # 位置编码表：按层类型（local/global）给出；hetero_rope 时两套 (θ,partial) 不同
    _rope_tables = make_rope_tables(cfg, a.seq)
    cos, sin = _rope_tables["local"]

    # ---- 优化器 / 调度器 ----
    if a.opt == "adamw":
        opt = T.optim.AdamW(params, lr=float(a.lr), betas=(float(a.beta1), float(a.beta2)),
                            eps=float(a.eps), weight_decay=float(a.wd))
    elif a.opt == "muon":
        # ★ 对齐 PyTorch `optim_v3.build_optimizers`：混合 Muon + AdamW。
        #   Muon 组=2D 隐藏层权重矩阵；AdamW 组=embed/head/norm/conv/门控/AttnRes 等。
        #   两个组各自 base lr（--muon-lr / --lr），调度器写 opt.lr 时按比例同时更新。
        _named = _named_params_pyt(P)
        _muon_p, _adamw_p, _ostat = OM.split_params_for_muon(_named)
        _ids_all = set(id(p) for p in params)
        _ids_split = set(id(p) for p in _muon_p) | set(id(p) for p in _adamw_p)
        if _ids_all != _ids_split:
            raise SystemExit("Muon 参数路由未覆盖/多出参数（all=%d split=%d）。修法：检查 "
                             "_named_params_pyt 映射" % (len(_ids_all), len(_ids_split)))
        if len(_muon_p) + len(_adamw_p) != len(_ids_split):
            raise SystemExit("Muon 参数路由出现重复参数（同一张量进了多个组）")
        opt = OM.MixedMuonAdamW(
            _muon_p, _adamw_p,
            lr_muon=float(a.muon_lr), lr_adamw=float(a.lr),
            weight_decay=float(a.wd),
            betas=(float(a.muon_beta1), float(a.muon_beta2)),
            eps=float(a.eps), momentum=float(a.muon_momentum),
             ns_steps=int(a.ns_steps), adjust_mode=str(a.muon_adjust),
             ns_dtype=str(a.ns_dtype).lower(),
             state_dtype=str(a._muon_state_resolved))
        print("[muon] Muon %d tensors / %.2fM params (lr=%g adjust=%s ns=%d ns_dtype=%s state=%s) | "
              "AdamW %d tensors / %.2fM params (lr=%g betas=(%g,%g))"
              % (len(_muon_p), _ostat["muon_numel"] / 1e6, float(a.muon_lr),
                 str(a.muon_adjust), int(a.ns_steps), str(a.ns_dtype).lower(),
                 str(a._muon_state_resolved),
                 len(_adamw_p), _ostat["adamw_numel"] / 1e6, float(a.lr),
                 float(a.muon_beta1), float(a.muon_beta2)), flush=True)
    elif a.opt == "int8gpu":
        # GPU 融合的量化 AdamW：量化/更新/反量化全在显存里，一次发射。
        # 默认 state="m8v16"：m 用 int8、v 用 bf16（≈3.06 字节/参数，安全）。
        # 纯 int8（≈2.125 字节/参数）**实测会发散**，必须显式 --allow-lossy-int8：
        #   4 层/20 步：step5 gnorm 405、step19 910（v 在 block 内被线性量化压成 0）
        #   bnb 能用全 int8 是因为用 256 项 quantile 非线性量化表。
        from tgai_go.train.int8_adamw_gpu import Int8AdamWGpu
        st = "int8" if getattr(a, "allow_lossy_int8", False) else "m8v16"
        opt = Int8AdamWGpu(params, lr=float(a.lr),
                           betas=(float(a.beta1), float(a.beta2)),
                           eps=float(a.eps), weight_decay=float(a.wd),
                           block=64, state=st)
        print("[int8gpu] state=%s，动量 %.3f 字节/参数（bf16 4.0，fp32 8.0）"
              % (st, opt.bytes_per_param()), flush=True)
    elif a.opt == "int8offload":
        # ★ 2026-12-04：m/v 状态常驻主机内存，按 chunk 流式进出 GPU。
        #   数值与 --opt int8gpu --allow-lossy-int8 完全一致（同一个内核与量化）。
        #   目标：48GB 单卡跑 5B（GPU 只剩 fp32 权重 + 梯度 ≈ 37.3 GiB）。
        from tgai_go.train.int8_offload import Int8AdamWOffload
        _cmb = max(8, int(getattr(a, "opt_chunk_mb", 256) or 256))
        _cpp = max(1, int(_cmb * 1024 * 1024 / 2.125))
        opt = Int8AdamWOffload(params, lr=float(a.lr),
                               betas=(float(a.beta1), float(a.beta2)),
                               eps=float(a.eps), weight_decay=float(a.wd),
                               block=64, chunk_params=_cpp)
        print("[int8offload] 状态常驻主机 %.2f GiB（%.3f 字节/参数），chunk=%d MiB(≈%.1fM 参数)"
              % (opt.host_bytes() / (1024 ** 3), opt.bytes_per_param(),
                 _cmb, _cpp / 1e6), flush=True)
    elif a.opt == "int8sqrt":
        # ★ 2026-12-04 实验路径：m/v 都用**平方根域** int8（2.125 B/参数）。
        #   目标：修掉纯 int8 的 v 下溢发散，比 m8v16 省约 0.94 B/参数。
        if not getattr(a, "allow_lossy_int8", False):
            raise SystemExit("--opt int8sqrt 是量化有损路径：请显式加 --allow-lossy-int8")
        from tgai_go.train.int8_adamw_gpu import Int8AdamWGpu
        opt = Int8AdamWGpu(params, lr=float(a.lr),
                           betas=(float(a.beta1), float(a.beta2)),
                           eps=float(a.eps), weight_decay=float(a.wd),
                           block=64, state="int8sqrt")
        print("[int8sqrt] m/v 均 sqrt 域 int8，%.3f 字节/参数"
              % opt.bytes_per_param(), flush=True)
    elif a.opt == "fp16mom":
        from tgai_go.train.opt_fp16mv import Fp16MomAdamW
        # ★ 2026-11-19 修「默认值陷阱」：`fp16` 存二阶动量必然下溢 ——
        #   v 常为 1e-8 量级，而 fp16 最小正规数 6.1e-5，开根后 denom≈eps，
        #   步长被放大几个数量级（实测第 3 步 loss 11.6→94.6，末值 275）。
        #   bf16 与 fp32 同指数范围、同样 2 字节，不会下溢 ⇒ 默认改用 bf16。
        #   要强制 fp16 必须显式传 --opt-state fp16，并会打印警告。
        st_ff = str(getattr(a, "opt_state", None) or "")
        if not st_ff:
            st_ff = "bf16"
        if st_ff == "fp16":
            print("[fp16mom] 警告：--opt-state fp16 会让二阶动量下溢，"
                  "历史上这条路会让 loss 发散。建议 bf16（同样 2 字节）或 fp32。",
                  flush=True)
        opt = Fp16MomAdamW(params, lr=float(a.lr), betas=(float(a.beta1), float(a.beta2)),
                           eps=float(a.eps), weight_decay=float(a.wd),
                           state=st_ff)
        print("[fp16mom] state=%s，动量 %.1f 字节/参数" % (st_ff, opt.bytes_per_param()),
              flush=True)
    elif a.opt == "adafactor":
        opt = T.optim.Adafactor(params, lr=float(a.lr), weight_decay=float(a.wd))
    elif a.opt == "int8":
        from tgai_go.train.int8_adamw import Int8AdamW
        opt = Int8AdamW(params, lr=float(a.lr), betas=(float(a.beta1), float(a.beta2)),
                        eps=float(a.eps), weight_decay=float(a.wd))
    else:
        raise SystemExit("未知的 --opt=%r。修法：用 adamw / fp16mom / adafactor / int8"
                         % (a.opt,))
    # ★ 梯度裁剪的缩放**融合进优化器内核**（只有 int8gpu 的 Int8AdamWGpu 支持）：
    #   defer 模式不物理缩放 6.8 GB 梯度，只返回 (norm, scale)，由内核读梯度时乘。
    #   其它优化器一律保持旧的物理缩放路径（拿到的仍是 float，行为不变）。
    _defer_clip = (a.opt in ("int8gpu", "int8offload", "int8sqrt"))
    # checkpoint 的优化器状态目前只实现了 AdamW 的 (t, m/v) 落盘。
    # 别的优化器不是"存不下"，而是存了也不能正确续训 —— 必须明确拒绝，不能静默错。
    if a.opt not in ("adamw", "fp16mom", "muon", "adafactor") and (
            a.ckpt_every > 0 or a.resume):
        # int8* 等量化/实验优化器仍明确拒绝（状态是量化/有损格式，未实现精确续训）。
        raise SystemExit(
            "--opt=%s 目前不支持 checkpoint 续训：已实现 adamw/fp16mom/muon/adafactor 的状态落盘，"
            "int8* 量化路径未实现。修法：用上述四种优化器，或去掉 --ckpt-every/--resume"
            "只做显存与吞吐验证。" % (a.opt,))
    # ---- 混合精度（AMP）----
    # gemm: 只把 GEMM 输入 cast 成 fp16（参数/激活/梯度仍 fp32，不需要 GradScaler）
    # mlp : MLP 块内激活存 fp16（省带宽，自带梯度缩放）
    # both: 两者都开
    # tf32: 只切 cuBLAS 的 TF32 math mode —— tensor core，但**没有任何 cast 发射**。
    #       2026-11-21 实测（5090 / seq512 / 12L / 848M / int8gpu）：
    #       off 0.1389 / gemm 0.1472（+6%，985 次 cast 发射 = 11.6 ms/步）/
    #       tf32 0.1359（−2.2%，峰值显存不变 11.22 GiB，20 步 loss 与 fp16 同轨迹）。
    #       为什么 TF32 能赢：这台机器是**主机受限**，一次内核发射值 11.7 µs，
    #       fp16 的 cast 账单比它买到的 GPU 时间还贵；TF32 不付这笔账。
    _AMP = {"gemm": a.amp in ("gemm", "both"), "mlp": a.amp in ("mlp", "both"),
            "tf32": a.amp == "tf32"}
    if _AMP["tf32"]:
        try:
            T.amp_on(dtype="tf32")
            print("[amp] tf32 math mode on（0 次 cast 发射）；state=%r"
                  % (T.amp_state(),), flush=True)
        except Exception as _e:
            raise SystemExit(
                "[amp] --amp tf32 在本机不可用：%r\n"
                "原因：TF32 需要 Ampere(sm_80)+；V100/P100 没有。"
                "修法：改用 --amp fp16 路径（--amp gemm）或 --amp off" % (_e,))
    if _AMP["gemm"]:
        # ★ 2026-11-20：这里**刻意**写死 fp16，并显式告诉用户 TG_BF16=1 被忽略了。
        #   为什么不是 bug 修一修就能开：`amp_api._set()` 对 fp16 分支会主动把
        #   `_bf16_state()["on"]` 置 False，所以 TG_BF16=1 在这条路径上**必然无效**
        #   （实测 amp_state() 一直是 {'fp16': True, 'bf16': False}）。
        #   而 bf16 GEMM 的权重影子缓存失效由 `_bf16_epoch_bump()` 负责，它只挂在
        #   `_Optim` 家族（`T.optim.AdamW` / opt_extra）的 step 上 ——
        #   `Int8AdamWGpu.step()`（--opt int8gpu，本基准/生产真用的那个）**没有调用它**
        #   ⇒ 直接放开 bf16 会用到上一步的 bf16 权重，梯度静默错掉（与 fp16 那次
        #   `grad_norm 12.49 → 145775` 是同一类事故）。
        #   所以在把 `_bf16_step_boundary()` 接进 Int8AdamWGpu 并做过数值对拍之前，
        #   这里只做"不再静默"：行为不变，但把原因写进日志。
        if _bf16_requested():
            print("[amp] 注意：TG_BF16=1 已被显式忽略 —— 本路径固定 fp16 GEMM；"
                  "bf16 需要先给 Int8AdamWGpu.step 接上 _bf16_step_boundary()"
                  "（否则影子权重会跨步变旧，梯度静默错）。state 会显示 fp16=True/bf16=False。",
                  flush=True)
        T.amp_on(dtype="fp16", weight_cache=not bool(a.amp_no_cache))
        # ★ 只把**参数**地址登记给 fp16 影子缓存：参数整步不变，缓存安全；
        #   激活/中间量不登记 ⇒ 每次现 cast，不可能读到池子复用留下的旧影子。
        try:
            ptrs = []
            for p_ in params:
                g = getattr(p_, "_gpu", None) or getattr(p_, "gpu", None)
                pv = int(getattr(g, "ptr", 0) or 0)
                if pv:
                    ptrs.append(pv)
            n_pin = rt.f16_cache_pin(ptrs) if ptrs else 0
            print("[amp] 已登记 %d 个参数地址给 fp16 影子缓存" % n_pin, flush=True)
        except Exception as _e:
            print("[amp] 参数登记失败（缓存将不生效，只影响速度）：%r" % (_e,), flush=True)
    if _AMP["mlp"]:
        from tgai_go.train import amp_mlp
        amp_mlp.enable()
    if a.amp != "off":
        print("[amp] mode=%s state=%r" % (a.amp, T.amp_state()), flush=True)

    sc = _sched_cfg(a, int(a.steps))
    # PyTorch 生产配方语义：warmup 第 0 步=base/warmup（不是 0），
    # 余弦阶段从 warmup 结束算，步数 >= total_steps 后钳制在 min_lr_ratio。
    sched = T.optim.lr_scheduler.CosineDecayLR(
        opt, total_steps=sc["total_steps"], warmup_steps=sc["warmup_steps"],
        min_lr_ratio=sc["min_lr_ratio"])
    print("[optim] AdamW lr=%.3e wd=%.3g betas=(%.3g,%.3g) eps=%.1e clip=%.3g"
          % (a.lr, a.wd, a.beta1, a.beta2, a.eps, a.grad_clip), flush=True)
    print("[sched] CosineDecayLR(PyT cosine_schedule) warmup=%d total=%d "
          "min_lr_ratio=%g eta_min=%.3e horizon=%d"
          % (sc["warmup_steps"], sc["total_steps"], sc["min_lr_ratio"],
             sc["eta_min"], sc["horizon"]), flush=True)

    # ---- 续训：恢复参数 / 优化器 / 调度器 / 数据位置 ----
    start_step = 0
    if saved is not None:
        if saved.get("accum") is not None and int(saved["accum"]) != int(accum):
            raise SystemExit("checkpoint 的 accum=%s 与本次 --accum=%d 不一致。"
                             "修法：续训用同一个 --accum（有效 batch 与数据位置口径）"
                             % (saved.get("accum"), accum))
        if saved.get("opt") is not None and str(saved["opt"]) != str(a.opt):
            raise SystemExit("checkpoint 的优化器=%s 与本次 --opt=%s 不一致。"
                             "修法：续训用同一个优化器（状态格式不同）"
                             % (saved.get("opt"), a.opt))
        if saved.get("opt_meta"):
            for _mk, _mv in saved["opt_meta"].items():
                if _mk in _opt_meta and _opt_meta[_mk] != _mv:
                    raise SystemExit("checkpoint 的优化器配置 %s=%r 与本次 %r 不一致。"
                                     "修法：续训用同一套 --muon-adjust/--ns-steps/"
                                     "--muon-state-dtype/--muon-beta*"
                                     % (_mk, _mv, _opt_meta[_mk]))
        if not a.reschedule:
            check_resume_state(saved, cfg,
                               {"base_lr": sc["base_lr"], "eta_min": sc["eta_min"],
                                "warmup_steps": sc["warmup_steps"],
                                "total_steps": sc["total_steps"],
                                "min_lr_ratio": sc["min_lr_ratio"],
                                "t_max": sc["t_max"]},
                               seed)
        else:
            print("[resume] --reschedule: LR plan may jump (intended)", flush=True)
        t_ld = _now()
        n_par = load_params(os.path.join(resume_dir, "params"), P)
        n_opt = load_optimizer(os.path.join(resume_dir, "opt"), opt)
        if saved.get("schedule_state"):
            sched.load_state_dict(saved["schedule_state"])
        corpus.load_state_dict(saved["data"])
        start_step = int(saved["step"])
        print("[resume] %s step=%d params=%d opt=%d data(epoch,rank,offset)=%s "
              "loaded=%.2fs"
              % (resume_dir, start_step, n_par, n_opt,
                 (corpus.epoch, corpus.rank, corpus.offset), _now() - t_ld), flush=True)

    if a.out:
        os.makedirs(a.out, exist_ok=True)
    if a.dry_run:
        print("[dry-run] data/model/optim OK; no step executed. pool=%s"
              % (rt.pool_stats(),), flush=True)
        return 0
    if start_step >= stop_step:
        print("[done] checkpoint 已经到 step %d >= 目标 %d，无需再训"
              % (start_step, stop_step), flush=True)
        return 0

    # ---- 训练 ----
    stop_ev = threading.Event()
    prof = {}
    th = threading.Thread(target=_vram_peak, args=(stop_ev, base_mib, prof), daemon=True)
    th.start()

    # ── 数据并行（可选）：--dp N 或 TGAI_DP_WORLD>1 时启用 ──
    #   契约（见 dist.DataParallel 的 docstring）：
    #     * 建好模型后先 broadcast 一次，保证各 rank 权重逐位相同；
    #     * 每个 rank 吃**不同的**样本（这里用"跳过前 rank 个 batch"的简单做法，
    #       多读 world-1 份数据换取实现简单、不碰语料迭代器的内部状态）；
    #       顺序上等价于「单卡 --batch world」按 rank 连续切分；
    #     * 反向之后、裁剪之前做 all_reduce（默认**取平均**）⇒ 与单卡语义一致；
    #       要让等效 batch 变大，按 world 放大 lr。
    _dp = None
    try:
        _dp_env = int(os.environ.get("TGAI_DP_WORLD", "1"))
    except Exception:                                    # noqa: BLE001
        _dp_env = 1
    _dpworld = int(a.dp) if int(a.dp) > 0 else _dp_env
    if _dpworld > 1:
        _rank_env = os.environ.get("TGAI_DP_RANK")
        if _rank_env is None or str(_rank_env).strip() == "":
            raise SystemExit(
                "数据并行需要每个 rank 显式给 TGAI_DP_RANK（当前 --dp %d）" % _dpworld +
                "。修法：两个进程分别设 TGAI_DP_RANK=0 / TGAI_DP_RANK=1，并且"
                " CUDA_VISIBLE_DEVICES 分别只暴露一张卡（0 / 1），"
                "TGAI_DP_JOB 两边必须一致")
        try:
            _rank_v = int(_rank_env)
        except (TypeError, ValueError):
            raise SystemExit("TGAI_DP_RANK=%r 不是整数" % (_rank_env,) +
                             "。修法：设成 0..%d" % (_dpworld - 1))
        if not (0 <= _rank_v < _dpworld):
            raise SystemExit("TGAI_DP_RANK=%d 越界（world=%d）" % (_rank_v, _dpworld) +
                             "。修法：rank 必须落在 [0, world) 内")
        from . import dist as _dist_mod
        _dp = _dist_mod.DataParallel(world=_dpworld)
        _dp.broadcast(params)                # ← 失败（含 NCCL 不可用）在这里就报
        if _dp.rank == 0:
            print("[dp] world=%d rank=%d job=%s dir=%s backend=%s"
                  % (_dp.world, _dp.rank, _dp.job, _dp.dir, _dp.backend), flush=True)
    _is_main = (_dp is None) or (_dp.rank == 0)
    _prefix = "" if _is_main else "[r%d] " % (_dp.rank,)
    # ★ 只有 rank0 写 train_log.jsonl：两个进程同时 append 同一个文件会交错出
    #   半行 JSON（实测按 8 KiB 缓冲写时更明显）。其余 rank 写**带后缀**的文件，
    #   这样「world=2 的 loss 轨迹」可以取各 rank 的均值与单卡 batch=2 对拍。
    if a.out and _is_main:
        log_path = os.path.join(a.out, "train_log.jsonl")
    elif a.out and _dp is not None:
        log_path = os.path.join(a.out, "train_log.r%d.jsonl" % int(_dp.rank))
    else:
        log_path = None
    log_f = open(log_path, "a", encoding="utf-8") if log_path else None

    hist_tail = []
    losses, secs = [], []
    ce_losses, aux_losses = [], []
    comm_hist = []                 # 每步 all_reduce 的墙钟（world=1 时全是 None）
    t_run0 = _now()
    step = start_step - 1
    aborted = None
    spikes = list(saved.get("spikes") or []) if saved is not None else []
    val_history = list(saved.get("val_history") or []) if saved is not None else []
    best_val = (float(saved["best_val"])
                if (saved is not None and saved.get("best_val") is not None)
                else float("inf"))
    best_val_step = saved.get("best_val_step") if saved is not None else None
    _spike_det = OBS.SpikeDetector(window=int(a.spike_window),
                                   sigma=float(a.spike_sigma))
    # ★ MoE 平衡状态：bias 跨步保留（随 checkpoint 存盘），scores/usage 每步刷新。
    _moe_state = {"bias": {}, "scores": {}, "usage": {}}
    if saved is not None and saved.get("moe_bias"):
        for _bk, _bv in saved["moe_bias"].items():
            _moe_state["bias"][int(_bk)] = np.asarray(_bv, np.float32)

    def _moe_bias_json():
        return {str(k): np.asarray(v, np.float32).astype(float).tolist()
                for k, v in _moe_state["bias"].items()}
    try:
        try:
            _LC0 = rt.launch_stats()["n"] if os.environ.get("TG_LAUNCH_STATS") else 0
        except Exception:  # noqa: BLE001
            _LC0 = 0
        _qk_tau = float(cfg.get("qk_clip_tau", 0.0) or 0.0)
        _qk_alpha = float(cfg.get("qk_clip_alpha", 0.5))
        _qk_every = int(cfg.get("qk_telemetry_every", 1) or 1)
        _qk_max = None
        _qk_entries = None
        _qk_clip_stats = None
        _qk_seen_max = 0.0
        _accum = int(accum)
        _accum_scale = 1.0 / float(_accum)
        for step in range(start_step, stop_step):
            lr = sched.step()
            t0 = _now()
            opt.zero_grad()
            _moe_state["scores"].clear()          # 只留本步的亲和度给 quantile bias 更新用
            _moe_state["usage"].clear()           # 只留本步使用率给 sign/aux-free bias 更新用
            _qk_collect = bool(_qk_tau > 0 and (step % _qk_every == 0))
            _micro_losses = []
            _micro_aux = []
            _fwd_s = 0.0
            _bwd_s = 0.0
            _comm_sum = 0.0
            _comm_any = False
            fmeta = None
            ids = labels = seg = None
            # ★ 真梯度累积（对齐 PyTorch Trainer：micro_step × accum → optim_step 一次）
            #   每个 micro-step：forward_loss（已含 aux/z-loss）→ loss*(1/accum) → backward；
            #   梯度在 backward 中自动累加（opt.zero_grad 只在 optimizer step 前做一次）。
            #   QKmax 遥测：语义是「最后一次 micro 的值」（_qk_max 只被最后一次覆盖，
            #   apply_qk_clip 只用它）⇒ Round 51 起只在最后一个 micro 计算遥测，
            #   省掉前面 47/48 的重复 O(S²) qk 扫描；数值与逐 micro 计算逐位相同
            #   （因为之前也只有最后一个值会保留/被使用）。MoE quantile/sign 的
            #   scores/usage 仍由最后一次 micro 覆盖（与 PyT 一致）。
            for _mi in range(_accum):
                if _dp is not None:
                    # 每个 rank 取不同的样本：先跳掉 rank 份，取自己那份，再跳掉后面剩下的。
                    for _ in range(_dp.rank):
                        corpus.take(int(a.batch))
                    ids, labels, seg = corpus.take(int(a.batch))
                    for _ in range(_dp.world - 1 - _dp.rank):
                        corpus.take(int(a.batch))
                else:
                    ids, labels, seg = corpus.take(int(a.batch))
                _t_fwd = _now()
                loss, fmeta = forward_loss(P, cfg, kinds, _rope_tables, sin, ids, labels, seg,
                                           top_k=int(a.top_k), shared=(not a.no_shared),
                                           use_seg=(not a.no_seg),
                                           ce_chunk=_ce_chunk_rows(
                                               getattr(a, "ce_chunk", 0)),
                                           moe_state=_moe_state,
                                           return_qk_max=(_qk_collect and _mi == _accum - 1))
                if _qk_collect and "qk_max" in fmeta:
                    _qk_max = fmeta["qk_max"]
                _fwd_s += _now() - _t_fwd
                lv_micro = _scalar(loss)
                if not _is_finite(lv_micro):
                    aborted = ("loss", lv_micro, step, ids, labels, seg)
                    break
                _micro_losses.append(lv_micro)
                _micro_aux.append(float(fmeta.get("aux", 0.0) or 0.0))
                # ★ 数据并行「反向即归约」：必须在 backward **之前**装钩子
                #   （accum==1 才用重叠；accum>1 时每个 micro 结束后 all_reduce，
                #    数学等价，只是不做反向重叠）。
                _ov = None
                if _dp is not None and _accum == 1 and _overlap_enabled():
                    try:
                        _ov = _dp.begin_overlap(params, order=_overlap_order(P, params))
                    except Exception as _ovexc:              # noqa: BLE001
                        # 重叠归约是可选优化：初始化失败只该退回老路径，不该把训练搞崩。
                        print("%s[dp] WARN 重叠归约初始化失败（%r）⇒ 本步退回不重叠路径"
                              % (_prefix, _ovexc), flush=True)
                        _dp.abort_overlap()
                        _ov = None
                _t_bwd = _now()
                try:
                    # R52: checkpoint-captured MoE aux/z-loss terms are added inside the
                    # checkpoint backward without passing through the outer loss scale;
                    # expose the same 1/accum scale there (accum==1 -> 1.0, bitwise unchanged).
                    _sv_prev = getattr(CLI, "_LOSS_BACKWARD_SCALE", 1.0)
                    CLI._LOSS_BACKWARD_SCALE = 1.0 if _accum == 1 else _accum_scale
                    try:
                        if _accum == 1:
                            loss.backward()
                        else:
                            (loss * _accum_scale).backward()
                    finally:
                        CLI._LOSS_BACKWARD_SCALE = _sv_prev
                except BaseException:
                    # 反向中途异常：会话可能已经把部分桶发了出去，必须拆掉传输/钩子。
                    if _ov is not None:
                        _dp.abort_overlap()
                    _ov = None
                    raise
                _bwd_s += _now() - _t_bwd
                del loss
                if _dp is not None:
                    _t_r = _now()
                    _st = None
                    if _ov is not None:
                        _st = _dp.finish_overlap()
                        _check_overlap_stats(_st, _dp.world)
                    if _st is None:
                        _dp.all_reduce_grads(params)
                    else:
                        if (os.environ.get("TG_DP_TIMING")
                                or (int(a.log_every) > 0
                                    and (step - start_step) % int(a.log_every) == 0)):
                            print("%s[dp-ov] exposed=%.2fms comm=%.2fms overlapped=%.2fms "
                                  "buckets=%d pending_zeroed=%s zero_filled=%d late=%d "
                                  "bwd=%.4fs open=%.2fms mode=%s params=%d deduped=%d"
                                  % (_prefix, _st.get("exposed_ms", -1.0),
                                     _st.get("comm_ms", -1.0),
                                     _st.get("overlapped_ms", -1.0),
                                     int(_st.get("buckets", 0)),
                                     str(_st.get("pending_zeroed")),
                                     int(_st.get("zero_filled", 0)),
                                     int(_st.get("late_buckets", 0)), _bwd_s,
                                     float(_st.get("open_ms", -1.0)),
                                     str(_st.get("mode")), int(_st.get("params", 0)),
                                     int(_st.get("deduped", 0))), flush=True)
                            if os.environ.get("TG_DP_OV_DEBUG") and _st.get("bucket_comm_ms"):
                                print("%s[dp-ov-dbg] per_bucket_ms=%s"
                                      % (_prefix, _st.get("bucket_comm_ms")), flush=True)
                    _cm = _now() - _t_r
                    _comm_sum += _cm
                    _comm_any = True
                    if os.environ.get("TG_DP_TIMING") and _st is None:
                        _nred = sum(1 for q in params if getattr(q, "grad", None) is not None)
                        _bytes = sum(int(q.grad._gpu.n) * 4 for q in params
                                     if getattr(q, "grad", None) is not None)
                        print("[dp] reduce %.4f s  grads=%d  bytes=%.2f GiB  => %.1f GB/s"
                              "[%s]"
                              % (_cm, _nred, _bytes / float(1 << 30),
                                 (_bytes / _cm) / 1e9 if _cm > 0 else 0.0,
                                 _dp.backend), flush=True)
            if aborted is not None:
                break
            if not _micro_losses:
                continue
            _n_used = len(_micro_losses)
            lv = sum(_micro_losses) / float(_n_used)
            _aux_mean = (sum(_micro_aux) / float(_n_used)) if _micro_aux else 0.0
            ce_loss = (sum(x - y for x, y in zip(_micro_losses, _micro_aux))
                       / float(_n_used))
            _comm_s = _comm_sum if _comm_any else None
            _t_opt = _now()
            # ★ 诊断钩子：把**每个参数**的梯度范数落盘（`TG_DP_DUMP_GRADS=<前缀>`）。
            #   放在裁剪之前、归约之后 —— 这时梯度已经是最终值。
            _dump_path = os.environ.get("TG_DP_DUMP_GRADS")
            if _dump_path:
                _dump_grad_norms(params, "%s.rank%d.step%d"
                                 % (_dump_path, int(getattr(_dp, "rank", 0)), int(step)),
                                 names=param_names_aligned(P, params))
            gscale = 1.0
            if float(a.grad_clip) > 0:
                if _defer_clip:
                    # 不物理缩放；scale 交给 opt.step 在内核里乘（省一趟 读+写）。
                    gnorm, gscale = T.clip_grad_norm_(
                        params, float(a.grad_clip), defer_scale=True)
                    gnorm = float(gnorm)
                    gscale = float(gscale)
                else:
                    gnorm = float(T.clip_grad_norm_(params, float(a.grad_clip)))
            else:
                gnorm = 0.0
            if not _is_finite(gnorm):
                aborted = ("grad_norm", gnorm, step, ids, labels, seg)
                break
            if _defer_clip:
                opt.step(grad_scale=gscale)
            else:
                opt.step()
            # ★ 参考 Trainer.optim_step()：opt.step() 之后立刻 update_moe_bias()，
            #   新 b 从下一步生效（因果性）。quantile 与 sign/aux-free 都需要。
            CLI.update_moe_bias(P, cfg, _moe_state)
            # ★ QK-Clip：在 opt.step() + MoE bias 更新之后，用本步 forward 的 QKmax 统计。
            #   参考 Trainer.optim_step 顺序：unscale→clip→step→update_moe_bias→apply_qk_clip。
            _qk_step_clip = 0
            if _qk_tau > 0 and _qk_max is not None:
                if _qk_entries is None:
                    _qk_entries = _qk_clip_entries(P, cfg)
                _qk_clip_stats = QKC.apply_qk_clip(
                    _qk_entries, _qk_max, tau=_qk_tau, alpha=_qk_alpha)
                _qk_step_clip = int(_qk_clip_stats.get("clipped_heads", 0))
                _qk_seen_max = max(_qk_seen_max,
                                   float(_qk_clip_stats.get("max_seen", 0.0)))
            # ★ 权重已更新 ⇒ 必须让 fp16 权重影子失效，否则下一步会用上一步的 fp16 权重。
            #   `cuda.py` 写明"缓存失效责任在调用方"；只 amp_on 不失效是静默错误。
            if _AMP["gemm"]:
                T.amp_invalidate()
                # ★ 还要清运行时层的 fp16 权重影子缓存：`cuda.py` 里那份 `_f16_cache`
                #   只有 Fp16MomAdamW 会主动清，`T.amp_invalidate()` 清的是模块级影子。
                #   不清就会用上一步的 fp16 权重做前向 ⇒ 梯度与当前权重不匹配（实测
                #   grad_norm 从 12.49 飙到 145775，训练直接坏掉）。
                try:
                    rt.f16_cache_clear()
                except Exception:
                    pass
            if _AMP["mlp"]:
                amp_mlp.invalidate()
            # ★ 2026-11-23：每步强制同步的成本实测约 11 ms/次（V100，docs/HOSTHOTSPOTS_2026-11-23.md）。
            #   它是为了「dt 计时准确 + 日志实时」，不是训练正确性所必需：
            #   设备侧算子天然按流有序，只有回读标量时才隐含同步。
            #   默认保持原行为（同步），设 TG_STEP_SYNC=0 可关掉做吞吐测量；
            #   关掉后日志里的 sec/tok_s 变成「主机发射时间」，不能当真实步时看。
            if _STEP_SYNC:
                rt.sync()
            _opt_s = _now() - _t_opt
            dt = _now() - t0
            if os.environ.get("TG_DP_TIMING"):
                print("%s[phase] fwd=%.4fs bwd=%.4fs opt=%.4fs total=%.4fs rest=%.4fs"
                      % (_prefix, _fwd_s, _bwd_s, _opt_s, dt,
                         dt - _fwd_s - _bwd_s - _opt_s), flush=True)
            _done = int(step) + 1
            _spike_info = _spike_det.check(ce_loss)
            _spiked = bool(_spike_info["spike"])
            _val = None
            _val_vm = None
            _val_nb = 0
            _val_improved = False
            if (int(a.val_every) > 0 and (_done % int(a.val_every) == 0)
                    and _is_main and _val_corpus is not None):
                # 对齐 PyTorch Trainer.validate：ds.order(epoch=999)
                _val_corpus.rewind(epoch=999)
                _bs = max(1, int(a.batch))
                _limit = min(int(a.val_batches) * _bs, int(_val_total))
                _batches = []
                _taken = 0
                while _taken < _limit:
                    _nb = min(_bs, _limit - _taken)
                    _batches.append(_val_corpus.take(_nb))
                    _taken += _nb
                _val, _val_nb, _per = eval_val_batches(
                    P, cfg, kinds, _rope_tables, sin, _batches,
                    top_k=int(a.top_k), shared=(not a.no_shared),
                    use_seg=(not a.no_seg),
                    ce_chunk=_ce_chunk_rows(getattr(a, "ce_chunk", 0)))
                _val_vm = OBS.val_metrics(_val, float(a.bytes_per_token))
                _val_improved = bool(_val < best_val)
                if _val_improved:
                    best_val = float(_val)
                    best_val_step = int(_done)
                val_history.append({
                    "step": int(_done), "val": float(_val),
                    "ppl": float(_val_vm["ppl"]), "bpb": float(_val_vm["bpb"]),
                    "bpb_k": float(_val_vm["bpb_k"]),
                    "bytes_per_token": float(a.bytes_per_token),
                    "batches": int(_val_nb)})
            if _spiked:
                _srec = {"step": int(_done), "loss": float(ce_loss),
                         "mean": float(_spike_info["mean"]),
                         "std": float(_spike_info["std"]),
                         "z": float(_spike_info["z"])}
                spikes.append(_srec)
                print("%s[spike] step=%d ce_loss=%.6f mean=%.6f std=%.6f z=%.2f (>%.1f) "
                      "action=%s" % (_prefix, _done, ce_loss, _srec["mean"],
                                     _srec["std"], _srec["z"], float(a.spike_sigma),
                                     str(a.on_spike)), flush=True)
            losses.append(lv)
            ce_losses.append(ce_loss)
            aux_losses.append(_aux_mean)
            secs.append(dt)
            comm_hist.append(_comm_s)
            hist_tail.append([int(step), round(lv, 8)])
            if len(hist_tail) > 64:
                del hist_tail[:-64]
            tok = int(a.batch) * int(_n_used) * int(cfg["seq"])
            rec = {"step": int(step), "loss": lv, "lr": float(lr), "gnorm": gnorm,
                   "accum": int(_accum), "micro": int(_n_used),
                   "ce_loss": ce_loss, "aux": _aux_mean,
                   "spike": _spiked,
                   "sec": dt, "tok": tok, "tok_s": tok / dt if dt > 0 else 0.0,
                   "comm_s": _comm_s,
                   "consumed": int(corpus.consumed),
                   "peak_live": int(rt.pool_stats()["peak_live_bytes"]),
                   "n_valid": fmeta["n_valid"]}
            if _qk_tau > 0 and _qk_max is not None:
                rec["qk_max"] = float(np.max(_qk_max))
                rec["qk_clipped"] = int(_qk_step_clip)
            if _spike_info["z"] is not None:
                rec["spike_z"] = float(_spike_info["z"])
            if _val is not None:
                rec["val_loss"] = float(_val)
                rec["val_bpb"] = float(_val_vm["bpb"])
                rec["val_ppl"] = float(_val_vm["ppl"])
                rec["val_batches"] = int(_val_nb)
            if log_f is not None:
                log_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                log_f.flush()
            if int(a.log_every) > 0 and ((step - start_step) % int(a.log_every) == 0
                                        or step == stop_step - 1):
                ps = rt.pool_stats()
                _qk_log = ((" qkmax=%.2f clip=%d" % (float(np.max(_qk_max)), _qk_step_clip))
                           if (_qk_tau > 0 and _qk_max is not None) else "")
                _val_log = ((" val=%.4f ppl=%.2f bpb=%.3f%s"
                             % (_val, _val_vm["ppl"], _val_vm["bpb"],
                                " best" if _val_improved else ""))
                            if _val is not None else "")
                _spike_log = ((" SPIKE(z=%.2f)" % _spike_info["z"])
                              if _spiked else "")
                print("%sstep %6d/%d loss=%.6f lr=%.3e gnorm=%9.3f %.3fs tok/s=%8.1f "
                      "peak_live=%.2fGiB consumed=%d%s%s%s%s"
                      % (_prefix, step, stop_step, lv, lr, gnorm, dt, rec["tok_s"],
                         _gib(ps["peak_live_bytes"]), corpus.consumed,
                         "" if _comm_s is None else " comm=%.3fs" % _comm_s,
                          _qk_log, _val_log, _spike_log),
                      flush=True)
            # ---- 周期性存档（★ 只有 rank0 写盘）----
            if (a.out and _is_main and int(a.ckpt_every) > 0
                    and (step + 1) % int(a.ckpt_every) == 0):
                d = save_run(a.out, step + 1, corpus, P, opt, sched,
                             state_extra={"seed": seed, "model": _jsonable(cfg),
                                           "schedule": dict(sc), "batch": int(a.batch),
                                           "accum": int(accum), "opt": str(a.opt),
                                           "opt_meta": _opt_meta,
                                           "moe_bias": _moe_bias_json(),
                                           "best_val": (None if not math.isfinite(best_val)
                                                        else float(best_val)),
                                           "best_val_step": best_val_step,
                                           "val_history": val_history,
                                           "spikes": spikes[-50:],
                                           "history_tail": hist_tail},
                             extra_meta={"loss": lv, "lr": float(lr)},
                             single_tg=bool(getattr(a, "ckpt_single_tg", False)))
                rm = ckpt.rotate(a.out, int(a.keep))
                print("[ckpt] %s rotated_out=%d" % (d, len(rm)), flush=True)
            if _spiked and str(a.on_spike) == "abort":
                aborted = ("spike", float(_spike_info["z"]), step, ids, labels, seg)
                break
    finally:
        stop_ev.set()
        th.join(timeout=3)
        if log_f is not None:
            log_f.close()

    # ★ 通信器在**所有 rank 都跑完训练之后**统一关闭（ncclCommDestroy 内部会等齐）：
    #   提前关会让还在最后一步 all_reduce 的 rank 挂住。
    if _dp is not None:
        _dp.close()

    # ---- NaN/Inf：停下 + 存现场（绝不静默继续）----
    if aborted is not None:
        kind, value, bad_step, ids, labels, seg = aborted
        _atag = "spike" if kind == "spike" else "nan"
        # ★ 每个 rank 都有自己的现场；文件名带 rank 后缀，避免 rank1 覆盖 rank0
        _nan_suf = "" if _is_main else "_r%d" % int(_dp.rank)
        dump = os.path.join(a.out or ".", _atag,
                            "%s_step_%06d%s" % (_atag, int(bad_step), _nan_suf))
        os.makedirs(dump, exist_ok=True)
        np.savez(os.path.join(dump, "batch.npz"), ids=ids, labels=labels, seg=seg)
        try:
            save_params(os.path.join(dump, "params"), P)
            save_optimizer(os.path.join(dump, "opt"), opt)
            with open(os.path.join(dump, "train_state.json"), "w", encoding="utf-8") as f:
                json.dump({"schema": SCHEMA, "step": int(bad_step), "kind": _atag + "_dump",
                           "seed": seed, "model": _jsonable(cfg), "schedule": dict(sc),
                           "data": corpus.state_dict(), "history_tail": hist_tail,
                           "bad": {"kind": kind, "value": value}}, f,
                          ensure_ascii=False, indent=1)
        except Exception as e:                    # pragma: no cover - 现场落盘失败
            print("%s[%s] WARN 现场落盘失败：%s" % (_prefix, _atag, e), flush=True)
        print("%s[%s] ABORT step=%d %s=%r dump=%s"
              % (_prefix, _atag, bad_step, kind, value, dump), flush=True)
        if _is_main:
            print("RESULT " + json.dumps({"status": "aborted", "kind": kind,
                                          "value": value, "step": int(bad_step),
                                          "dump": dump},
                                         ensure_ascii=False), flush=True)
        return 2

    # ---- 收尾存档（★ 只有 rank0 写盘）----
    final_dir = None
    if a.out and not a.no_final_save and _is_main:
        final_dir = save_run(a.out, step + 1, corpus, P, opt, sched,
                             state_extra={"seed": seed, "model": _jsonable(cfg),
                                          "schedule": dict(sc), "batch": int(a.batch),
                                          "accum": int(accum), "opt": str(a.opt),
                                          "opt_meta": _opt_meta,
                                          "moe_bias": _moe_bias_json(),
                                          "best_val": (None if not math.isfinite(best_val)
                                                       else float(best_val)),
                                          "best_val_step": best_val_step,
                                          "val_history": val_history,
                                          "spikes": spikes[-50:],
                                          "history_tail": hist_tail},
                             extra_meta={"loss": losses[-1] if losses else None,
                                         "final": True},
                             single_tg=bool(getattr(a, "ckpt_single_tg", False)))
        rm = ckpt.rotate(a.out, int(a.keep))
        print("[ckpt] final %s rotated_out=%d" % (final_dir, len(rm)), flush=True)

    ps = rt.pool_stats()
    steady = secs[2:] if len(secs) > 3 else (secs[1:] if len(secs) > 1 else secs)
    _comm_vals = [float(x) for x in (rec_comm for rec_comm in comm_hist) if x is not None]
    _world = 1 if _dp is None else int(_dp.world)
    res = {
        "status": "ok",
        "schema": SCHEMA,
        "seed": seed,
        "cfg": _jsonable(cfg),
        "opt": str(a.opt),
        "opt_meta": _opt_meta,
        "qk_clip": ({"tau": _qk_tau, "alpha": _qk_alpha,
                     "telemetry_every": _qk_every, "max_seen": _qk_seen_max,
                     "qk_max_last": (None if _qk_max is None else _qk_max.tolist())}
                    if _qk_tau > 0 else None),
        "kinds": kinds,
        "step_range": [int(start_step), int(step) + 1],
        "losses": [round(x, 8) for x in losses],
        "ce_losses": [round(x, 8) for x in ce_losses],
        "aux_losses": [round(x, 8) for x in aux_losses],
        "loss_first": losses[0] if losses else None,
        "loss_last": losses[-1] if losses else None,
        "val_history": val_history,
        "best_val": (None if not math.isfinite(best_val) else float(best_val)),
        "best_val_step": best_val_step,
        "val_every": int(a.val_every),
        "val_batches": int(a.val_batches),
        "val_data": (list(a.val_data) if a.val_data else None),
        "bytes_per_token": float(a.bytes_per_token),
        "bpb_k": float(a.bytes_per_token) * math.log(2.0),
        "spikes": spikes,
        "spike": {"window": int(a.spike_window),
                  "sigma": float(a.spike_sigma),
                  "on_spike": str(a.on_spike)},
        "step_s_mean": float(np.mean(secs)) if secs else None,
        "step_s_steady": float(np.mean(steady)) if steady else None,
        "tok_s_steady": (int(a.batch) * accum * int(cfg["seq"]) / float(np.mean(steady))
                         if steady else None),
        "batch": int(a.batch),
        "accum": int(accum),
        "world": _world,
        "global_batch": int(a.batch) * accum * _world,
        "dp": (_dp.stats() if _dp is not None else None),
        "comm_s_median": float(np.median(_comm_vals)) if _comm_vals else None,
        "comm_s_min": float(np.min(_comm_vals)) if _comm_vals else None,
        "comm_s_max": float(np.max(_comm_vals)) if _comm_vals else None,
        "comm_frac": (float(np.median(_comm_vals)) / float(np.mean(steady))
                      if _comm_vals and steady else None),
        "gpu_index": _gpu_query_index(),
        "pool_peak_live_bytes": int(ps["peak_live_bytes"]),
        "pool_peak_bytes": int(ps["peak_bytes"]),
        "pool_peak_live_gib": round(_gib(ps["peak_live_bytes"]), 3),
        "nvidia_base_mib": base_mib,
        "nvidia_peak_mib": prof.get("peak_mib"),
        "data": corpus.stats(),
        "consumed": int(corpus.consumed),
        "data_state": corpus.state_dict(),
        "params": nparam,
        "wall_sec": round(_now() - t_run0, 3),
        "log": log_path,
        "resume": resume_dir,
        "out": a.out,
        "final_ckpt": final_dir,
    }
    if _is_main:
        print("RESULT " + json.dumps({k: v for k, v in res.items() if k != "losses"},
                                     ensure_ascii=False), flush=True)
        print("losses %r" % (res["losses"],), flush=True)
        if a.json_out:
            with open(a.json_out, "w", encoding="utf-8") as f:
                json.dump(res, f, ensure_ascii=False, indent=1)
    else:
        print("%s[done] step=%d world=%d backend=%s"
              % (_prefix, int(step) + 1, _world, _dp.backend), flush=True)
    if os.environ.get("TG_LAUNCH_STATS"):
        try:
            _st = rt.launch_stats()
            _per = (_st["n"] - int(globals().get("_LC0", 0))) / float(max(1, int(step) + 1 - start_step))
            _top = sorted((_st.get("by_name") or {}).items(), key=lambda kv: -kv[1])[:15]
            _msg = ("[launch-dbg] total=%d per_step=%.1f | top(kernel:count): %s\n"
                    % (_st["n"], _per,
                       ", ".join("%s:%d" % (k, v) for k, v in _top)))
        except Exception as _e:  # noqa: BLE001
            _msg = "[launch-dbg] error: %r\n" % (_e,)
        os.write(1, _msg.encode("utf-8", "replace"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

# ORV ↔ PyTorch 逐算子精度审计（2026-12-16，V100 / torch 2.6.0+cu124）

目标：给用户要求的「数学绝对对齐」提供可复现的逐算子证据，并定位 `csa=1 faithful`
对拍里 logits max_abs=1.467 的根因。

可复现脚本：`lab/rent/parity_remote/op_precision_audit.py`（输出一行 `OPAUDIT:{json}`）。

环境：V100 32GB；PyTorch `2.6.0+cu124`；ORV 1.0.36 overlay（`D:\orv_work\orv_1036`）；
配置 `d=512, L=4, E=4, n_q=8, d_ff=2048, vocab=96000, seq=256`，`csa=1`，
`attn_res + moe_post_norm + tie`（即触发异常的 `csa=1 faithful` 形态），
`attn_res_block=8`（AttnRes 恒等；异常仍在 ⇒ 与 AttnRes 数学无关）。

## 结果

| 算子/量 | 比较方式 | 结果 |
|---|---|---|
| GEMM（512×512 / 512×2048 / 2048×512 / router） | 随机 fp32 输入，ORV `@` vs torch `@` | **max_abs = 0；bitwise_eq = 1.0**（cuBLAS 路径逐位相同） |
| RMSNorm（ln1） | 同输入同权重，ORV `V.rmsnorm_orv` vs PyT `RMSNorm` | max_abs 4.77e-7（max_rel 2.38e-7，~1–4 ulp） |
| softmax（E=4） | 同 logits，ORV `T.functional.softmax` vs `torch.softmax` | max_abs 1.19e-7（max_rel 7.2e-7） |
| exp / tanh | 4096 个 [-20,20] 随机值 | **max_abs = 0**（逐位相同） |
| SiTU-GLU（shared expert） | 同输入同权重 | max_abs 8.94e-8（~1 ulp） |
| RoPE cos/sin 表 | 256×64，θ=500000 | cos/sin max_abs 5.96e-8（1 ulp） |
| AttnRes（block/fast/cat） | 同输入同投影权重 vs PyT `BlockAttnRes` | 2.68e-7 / 2.98e-7 / 2.38e-7（~1–2 ulp） |
| attention（layer0，同输入同权重） | ORV `CLI._attention_qk_norm` vs PyT `GlobalAttention` | max_abs 2.53e-7 |
| MoE MLP（layer0，同输入同权重） | ORV route+dispatch+post_norm+shared vs PyT `MoEv3` | max_abs 9.54e-7 |

### PyTorch 自身的归约不是 correctly-rounded

| 量 | 逐位等于「double 计算后舍入到 fp32」的比例 | 最大偏差 |
|---|---|---|
| `torch.rsqrt(float)`（200k 随机值） | **76.9%** | 1.9e-6 |
| `torch.mean(float)`（2048 行 × 512） | **68.5%** | 1.19e-7 |

⇒ PyTorch 的 `torch.rsqrt` 是近似实现（与 CUDA `rsqrtf` 同类），`mean` 是固定
block/warp 归约顺序的 fp32 求和。**ORV 不应单方面换成 `__frsqrt_rn`/double 累加去“提精度”**：
那样会在约 23% 的输入上与 PyTorch 偏离更多（本轮实测过并已回退，`cuda.py` 保持
`rsqrtf` + 现有 block-tree 归约）。

## 根因（csa=1 faithful 的 1.467 异常）

逐层 replica 定位（`loss_curve_parity.py` 的 `[diag] max@/perpos` + 临时 replica）：

1. `csa=1 + attn_res + post_norm + tie + sign/top_k=2 + seq256/data_seed42` 下，
   layer0 输出与 PyT 差 **4.6e-6**（layer0 残差流幅度小，RMSNorm 把相对差放大；
   同输入下的算子误差只有 1e-6 量级）。
2. **layer1 token 238** 的 router logits（PyT）：
   `[0.053095, 0.468043, 0.10818419, 0.10818442]`，专家 2/3 仅差 **2.4e-7**。
   PyT 的 fp32 softmax 把两者**舍入成完全相同的 0.2283351868** → `torch.topk`
   按小下标选专家 2；ORV 的 router logits 偏 1.4e-6、softmax 后差 1.3e-7 → 选专家 3。
   之后因果注意力把差异传播到 position 238–254，最终 logits max_abs=1.467、loss 差 6e-4。
3. 这不是公式/算法错：`--top_k 1`、`--top_k 3`、`--quantile`、`--layers 2`、
   `--data_seed 43`、`--seq 128/384` 全部对拍通过（logits ~5e-6）；`TG_MOE_MERGED=0`
   仍异常；`attn_res_block=8`（AttnRes 恒等）仍异常。

## 结论与口径

- 语义/公式层面：**逐项一致**（GEMM 逐位；其余算子 1–4 ulp；同输入 layer0 约 1e-6）。
- 数值层面：残差来自 **fp32 归约顺序**（RMSNorm 的 mean、softmax 的 sum/乘除、
  cuBLAS 已逐位一致）与 **fp32 softmax 舍入恰好抹平 2.4e-7 的 logit 差**触发的离散 router
  tie 翻转；这是 IEEE-754 非结合律 + top-k 不连续的结果，不是
  “ORV 少算/算错”任何一项。
- 若要连这种近 tie 也逐位一致，需要逐算子复刻 PyTorch 的 CUDA 归约 kernel 顺序；
  本引擎选择保持通用内核（不针对 PyTorch 内部归约顺序硬编码）。已把
  `op_precision_audit.py` 作为回归基准，后续改动需保持上表量级不退化。
- 严格对拍门禁（建议）：
  - GEMM 必须 bitwise；
  - 单算子：RMSNorm ≤1e-6、softmax ≤2e-7、SiTU ≤2e-7、RoPE 表 ≤1e-7、AttnRes ≤4e-7；
  - 同输入 layer0 输出 ≤2e-6；
  - 多步轨迹：必须同时报告 loss/gnorm/weight 偏差，并标注是否发生离散 tie/路由翻转
    （发生翻转时单列原因，不按“曲线通过”处理）。

## 2026-12-16 后续更新：多步漂移主因（parity harness tie bug）已修

`lab/rent/parity_remote/faithful_parity.py::set_orv` 旧实现把每个叶子各建一个新 ORV Tensor，
导致 tied 模型的 `P["head"]` 与 `P["emb"]` 被拆成两个独立参数（step0 数值相同 ⇒ logits
逐位一致；但 step1 起 ORV 优化器对两个参数各拿一半梯度/各一份 AdamW 状态，而 PyTorch
tied 参数拿两条路径梯度之和 + 一份状态）。已用 `id(node)` memo 修复，保持 tied 同一张量。

修复后重跑 csa=4 faithful 10 步（d512/L4/E4/nq8/d_ff2048/vocab96000/seq256）：
loss rel diff **max 1.65e-6 / median 1.35e-6 / final 1.57e-6**（修复前早期 s10b 为
max 5.18e-3 / final 2.32e-4）。即此前多步 loss/gnorm 漂移主要是对拍 harness 的 tie 拆解
缺陷，不是 ORV 数学/优化器差异。`csa=1` 异常的 step0 路由近 tie 分析不受影响（step0 两侧
权重数值相同）。详见 `docs/measurements/HETERO_MQA_PRESET_20261216.md`。

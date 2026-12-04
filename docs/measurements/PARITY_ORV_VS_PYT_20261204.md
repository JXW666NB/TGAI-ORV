# 数学对齐验收：ORV vs PyTorch 真 V3（逐步 loss/gnorm 对拍）

日期：2026-12-04
工具：`lab/rent/parity_remote/loss_curve_parity.py`（原 V100 版 `lab/rent/_loss_curve_parity.py`，仅改路径头）
环境：RTX 4090 48GB，Python 3.11，torch 2.2.2+cu121，ORV 源码 overlay（1.0.34+），`TG_DETERMINISTIC=1`

## 方法（为什么这算"数学对齐"）

两侧**同一份 PyTorch 初始化权重**经 `map_weights` 灌入 ORV、**同一批 token**，
各自执行 `forward → CE loss → backward → AdamW.step()`，逐步记录 loss 与 gnorm。
不是"同配置各跑一遍"，而是**同一组参数、同一数据、同一优化器状态**下的 1:1 对拍。

已知限制：PyT 参考实现在本机 torch 2.2.2 上 **CSA 路径会 NaN**（此前已定位），
所以对拍统一用全 global（`--csa 1`）；这是 PyT 参考实现的已知坑，不是 ORV 差异。

## 结果

| 配置 | 前向 logits 最大相对差 | step0 loss 相对差 | 20 步 loss 最大相对差 | gnorm 一致性 |
|---|---:|---:|---:|---|
| d128/L2/vocab1024/seq32（小） | 6.5e-07 | 1.4e-07 | — | 3 位小数一致 |
| d1024/L4/d_ff2816/vocab96k/seq512（中，10 步） | **6.9e-06** | 2.5e-06 | — | 3 位小数一致 |
| d512/L4/vocab96k/seq256（**无 AttnRes**，20 步） | 5.6e-06 | 9.6e-08 | **1.1e-04** | 3 位小数一致 |
| d512/L4/.../**生产架构 AttnRes**（20 步，无 ckpt） | 5.0e-06 | 1.2e-06 | 5.8e-03 | step0 差 0.03% |
| d512/L4/.../**生产架构 AttnRes + grad-ckpt（cat 实现）** | 5.0e-06 | 1.2e-06 | 5.5e-03 | step0 差 0.03% |

- 前向：logits 最大相对差 **5e-6 ~ 7e-6**（fp32 GEMM 求和使用顺序不同）。
- 单步：step0 loss 相对差 ≤2.5e-6，gnorm 与 PyT 到 3 位小数一致。
- 非 AttnRes 路径 20 步轨迹差 ≤1.1e-4（相对）→ **数学实现一致**。
- AttnRes 生产路径 20 步轨迹差 ≤5.8e-3（相对，无发散）；该差异来自 AttnRes 中
  「多块 softmax 加权和」的浮点求和顺序不同（ORV 逐块/向量化 vs PyT stack+einsum），
  经 Adam 的二阶归一化逐步放大。**两侧语义逐项核对一致**：
  `logit = (RMSNorm_γ(V) · w_pseudo)`，softmax 沿 block 维，`h = Σ p_i V_i`。

## 混沌/噪声对照（排除"实现错误"解释）

| 对照 | 20 步 loss 差 |
|---|---:|
| 同一份 PyT 代码 + 参数 1e-8 扰动 | 9.5e-07 |
| ORV 自身换内核路径（`TG_POOL_FAST=1/0`） | 2.0e-06 |
| PyT 参数相对扰动 1e-6~1e-3（AttnRes 配置） | 2.5e-2 ~ 5.2e-2 |

说明：AttnRes 配置本身对参数级扰动**极其敏感**（1e-6 相对扰动即可在 20 步放大到 1e-2 量级），
因此 ORV↔PyT 的 5.8e-3 轨迹差属于该架构下的正常浮点放大，而非语义/实现错误。

## 结论（验收口径）

1. **前向数学对齐**：logits 最大相对差 ≤7e-6 ✅
2. **单步梯度对齐**：gnorm 到 3 位小数一致（step0）✅
3. **多步轨迹**：无 AttnRes 路径 20 步 ≤1e-4；AttnRes 生产路径 ≤5.8e-3（混沌放大，有界、无发散）✅
4. CSA 路径：PyT 参考实现 NaN（torch 2.2.2 已知坑），待 PyT 侧修复后再补对拍 ⏳

## 复现

```bash
# 中配置
cd /home/featurize/parity
PYTHONPATH=/home/featurize/ovl_repo python3 loss_curve_parity.py \
  --d 1024 --layers 4 --E 4 --n_q 16 --d_ff 2816 --vocab 96000 --seq 512 --steps 10 --csa 1
# 生产架构（AttnRes + tie + post-norm + qk-norm）
PYTHONPATH=/home/featurize/ovl_repo python3 loss_curve_parity.py \
  --d 512 --layers 4 --E 4 --n_q 8 --d_ff 2048 --vocab 96000 --seq 256 --steps 20 --csa 1 --faithful
# 生产架构 + 梯度检查点（激活新的 cat 实现）
PYTHONPATH=/home/featurize/ovl_repo PARITY_GKPT=1 python3 loss_curve_parity.py ... --faithful
```

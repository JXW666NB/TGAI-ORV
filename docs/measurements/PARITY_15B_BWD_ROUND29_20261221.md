# Round 29：1.5B 生产预设（save_v3_1_5b）低负载 step0 forward+backward / 逐参数梯度对拍（2026-12-21）

> 环境：V100 32GB / torch 2.6.0+cu124 / ORV 1.0.36；**低负载**（B=1, seq=128, fp32，无优化器步进）。
> 证据：`docs/measurements/parity_20261221/r29_15b_bwd_raw.txt`；
> 脚本：`lab/rent/parity_remote/parity_15b_backward.py`。
> 这是 Round 18 的 1.5B 前向对拍之后，第一次把 1.5B 生产预设的 **反向 + 全参数梯度** 落成可复现数据。

## 1. 构造

- PyTorch：`model_v3.preset("save_v3_1_5b")`，`max_seq_len=1024`，`torch.manual_seed(1234)`；
  `ids` 用 `np.random.default_rng(2026)` 生成 seq=128/B=1；`seg=0`。
- forward：`out = mod(ids, targets=ids, seg_id=seg, return_qk_max=False)`；`loss_ce=out[1]`；
  `aux=mod.aux_loss()`；`total = loss_ce + aux`；`total.backward()`。
- ORV：`--preset save_v3_1_5b --seq 128 --max-seq 1024`；`CLI.build` + `FP.map_weights/set_orv`
  与 PyT 同权重；`VP.forward_loss(..., include_aux=True)` → `loss.backward()`。
- gnorm：PyT `torch.nn.utils.clip_grad_norm_(mod.parameters(), 1e30)`（只求范数不改梯度）；
  ORV `T.clip_grad_norm_(CLI.params_of(P), 1e30)`。
- 逐参数梯度映射：`VP._named_params_pyt(P)` → `MP._map_orv_to_pyt_name`；`csa_conv.weight`
  按 PyT 卷积核翻转 reshape，`csa_gate`/`attn_res.*` 按 ORV shape reshape；PyT 侧梯度先拷 CPU。
- 内存顺序：PyT 前向+反向 → 映射 ORV 权重 → PyT 梯度拷 CPU 并删 PyT 模型 → ORV 前向+反向。

## 2. 结果

### 2.1 loss / aux / gnorm

| 指标 | PyTorch fp32 | ORV fp32 | 相对差 |
|---|---:|---:|---:|
| loss_ce | 11.805703163146973 | 11.805704168975353 | 8.52e-8 |
| aux | 0.02777857333421707 | 0.02777857333421707 | **0.0** |
| loss_total | 11.833481788635254 | 11.83348274230957 | **8.06e-8** |
| **gnorm** | **24.398197174072266** | **24.39817483047848** | **9.158e-7** |

（loss_total 的 PyT 值随运行有 1e-8 级波动；同一次运行里 ORV 与 PyT 的 aux 逐位相同。）

### 2.2 逐参数梯度（1075 个匹配参数；全部 shape 匹配）

- **最大绝对差：1.0328e-6**（`layers.0.attn.v_down.weight`，ref_max 0.585，rel 1.77e-6）
- **max_abs / gnorm：4.23e-8**
- `mean_eq_frac = 1.50%`（float32 梯度并非逐位；差在 1e-6 绝对量级）
- `ref_max >= 1e-6` 的显著梯度（1073 个）里 **worst max_rel = 3.98e-6**
  （`layers.13.attn.csa_gate`，ref_max 4.75e-5）；随后 `k_norm.weight` 3.96e-6、
  `layers.2.attn.k_norm.weight` 3.85e-6、`attn_res.gn_mlp` 3.75e-6。
- 所有 1075 个里 `max_rel = 9.02e-3` 来自 ref_max≈0 的极小梯度（如 `attn_res.w_mlp` 5e-15），
  不代表显著误差。
- **未匹配 15 个**：全部是 `pyt_none`（PyT 该参数 `grad is None`）——未选中的专家
  （layers.0 experts 1/9/15 × w1/w2/w3 = 9）与未使用的 attn_res 参数（layer0/1，共 6）。
  **这些参数 ORV 侧梯度也全为零**（`orv_nonzero_when_pyt_none=0`），不存在单边更新。
  `miss_kind = {map:0, pyt_none:15, orv_none:0, shape:0}`。
- 最大绝对差集中在 `layers.0.attn.v_down/k_down/kv_down.weight` 与 `embed.weight`
  （1e-6~5e-7 绝对，ref 0.2~0.6；相对 ~1–2e-6）；不是系统性偏差。

### 2.3 显存 / 耗时（低负载，单次实测）

| | PyT fp32 | ORV fp32 |
|---|---:|---:|
| μs 级别前向 wall | 0.453 s | 0.344 s |
| 反向 wall | 0.391 s | 0.297 s |
| 峰值 allocated（含梯度/激活） | 12683 MB | 11858 MB |
| 建模（PyT）/ 权重映射（ORV） | 14.83 s | 27.17 s |

- ORV 低负载前向+反向各约 0.3–0.34s（PyT 约 0.39–0.45s）；峰值 11.9 GB vs 12.7 GB；
  总探针 60s（含 1.5B 建模/映射与 CPU 梯度搬运）。
- 这是 **seq=128/B=1 低负载**，不是满配置（16E/seq1024）基准；满负荷仍需等最终验收卡。

## 3. 解读 / 限制

1. 1.5B 预设的 **loss_total 已到 8e-8、aux 逐位、gnorm 9.2e-7、全参数梯度 max_abs 1e-6、
   显著相对误差 ≤4e-6** —— 机器精度量级，但**不是逐位**。
2. 梯度误差与 Round 28 后 hidden residual 一致：主要剩 attention softmax/SDPA ~2.2e-7、
   RoPE 表 1 ulp、部分 elementwise 1 ulp（SiTU/gate 等）；RMSNorm/CE 已逐位/近逐位。
3. 仅 step0、fp32、无优化器；`--amp fp16`、`--accum`、`--ns-dtype fp16` 的生产训练路径未在此
   探针覆盖；生产 fp16 NS 边界翻转见 Round 28。
4. 1.5B 满配置（16E/seq1024）多步 / WHEA 风险验证仍留给最终验收。
5. 本轮只新增探针与证据，无 ORV 核心代码改动；未 push、未发版。

# Round 31：MoE 生产 `moe_impl=sorted` 语义对齐 + PyTorch `_pad_to_multiple(seg, 8)`（2026-12-21）

> 背景：Round 17 的生产配方审计（`PROD_RECIPE_GAP_20261216.md`）把 `moe_impl=sorted`
> 列为「ORV 未实现」的缺口。本轮核对源码发现 ORV 的 merged top-k 路径已经在结构上是
> PyTorch sorted 的对应实现（展平 (token,slot) → 全局稳定 argsort → 逐专家连续切片 →
> index_copy/散射回原位 → 按 slot 求和），并用 step0 对拍量化；同时补掉唯一漏掉的
> **`_pad_to_multiple(seg, 8)`** 语义。
>
> 证据：`docs/measurements/parity_20261221/r31_*`；脚本：
> `moe_sorted_parity_probe.py`、`situ_expert_pad8_probe.py`。

## 1. 源码对应关系（PyTorch `model_v3.py::MoEv3.forward` sorted 分支）

PyTorch sorted（cfg.moe_impl='sorted'，生产日志 `_train.log` 使用）：

```
ids_flat = topi.reshape(-1); gate_flat = gate.reshape(-1)
x_dup = xf.repeat_interleave(top_k, dim=0)
sorter = torch.argsort(ids_flat, stable=True)
x_sorted = x_dup.index_select(0, sorter); g_sorted = gate_flat.index_select(0, sorter)
for eid: seg = x_sorted[start:end]; seg_p, n = _pad_to_multiple(seg, 8)
         sorted_out[start:end] = experts[eid](seg_p)[:n] * g_sorted[start:end].unsqueeze(-1)
out_flat = torch.empty_like(sorted_out).index_copy(0, sorter, sorted_out)
out = out_flat.view(N, top_k, D).sum(dim=1)
```

ORV `v3_moe.moe_topk_orv`（merged=True，默认）：
`x_rows = index_select(x, tok)`（tok = repeat token ids）→ `moe_dispatch_orv`（全局
stable argsort + 逐专家切片 + SiTU-GLU + gate × → `S.scatter_add(..., order, N*k)` 等价
index_copy）→ `S.scatter_add(y, tok, N)`（等价 view(N,k,D).sum(1)，k=2 时加法顺序一致）。

## 2. 发现并修复：`_pad_to_multiple(seg, 8)`

PyTorch 在两个 MoE 实现里都会对每个专家的 seg 做：重复最后一行把行数补到 8 的倍数 →
expert GEMM → `[:n]` 截断。cuBLAS 会按 M 选择 kernel，**是否补齐会改变低位**。
`situ_expert_pad8_probe.py`（D=128,F=256,随机权重，V100）实测：

| m | ORV unpadded vs PyT unpadded | ORV unpadded vs PyT padded | ORV padded vs PyT padded |
|---:|---:|---:|---:|
| 1,7,8,9,31,33,64,65,100,127,129 | 0.0 / 1.0 | 0.0 / 1.0 | 0.0 / 1.0 |
| **63** | **0.0 / 1.0** | **1.788e-7 / eq 0.122** | **0.0 / 1.0** |

⇒ 此前 ORV 在部分未对齐专家行数上必然和 PyTorch sorted/mask 差 1–2 ulp。修复（`v3_moe.py`
`moe_dispatch_orv` 的逐专家切片）：`pad_idx = [0..m-1] + [m-1]*(8-m%8)` →
`index_select` 补齐 → `V.situ_glu_orv` → `index_select(0, [0..m-1])` 截断；补齐行不进入
loss，梯度只经前 m 行回传，语义与 PyTorch 一致。V100 备份 `v3_moe.py.bak_r31_pad8`。

## 3. 对拍（`moe_sorted_parity_probe.py`，d128/L4/E2/seq64 B2，step0 fp32）

PyT `make_tcfg("sorted")` 与 ORV（同种子同权重，`build_orv`）forward+backward 对拍：

| | before（无 pad） | after（pad8） |
|---|---:|---:|
| loss_total rel | **0.0** | **0.0** |
| gnorm rel | 5.537e-8 | 5.537e-8 |
| grads n | 100 | 100 |
| all grads max_abs | 1.639e-7 | 1.378e-7 |
| all grads mean_eq | 4.46% | 4.29% |
| **ffn 类梯度 max_abs / max_rel** | **3.073e-8 / 9.21e-7** | **2.794e-8 / 1.02e-6** |
| attn 类梯度 max_abs | 1.639e-7 | 1.378e-7 |
| attn_res 类 max_abs | 7.567e-9 | 7.567e-9 |

- 本小模型专家计数未碰到 pad 敏感尺寸，aggregate 变化在 run-to-run 波动内；**无回归**。
  loss 与 gnorm 一致；剩余梯度差以 attention（SDPA 等）为主，MoE 本体（含 sigmoid/div 已逐位）
  的 ffn 梯度已到 1e-8 量级。
- `moe_module_probe.py` 复测（d1024/L4/E2/seq128 B1，`r31_moe_module_after_pad_raw.txt`）：
  `s_all / gates / routed / post_norm / final` 全部 **0.0 / eq 1.0**（pad 改动未破坏）。
- 未匹配参数仍是 6 个未使用的 attn_res（layer0/1）；与之前相同。
- 测试：13 个相关文件 **77 passed, 1 failed**（仍为无关 `test_schedule_cfg_and_resume_check`）。

## 4. 结论与限制

1. 生产日志的 `moe_impl=sorted` 语义在 ORV 已有对应实现（merged top-k）；本轮补上
   `_pad_to_multiple(7→8)` 后，与 PyTorch sorted 的前向 loss 逐位 0.0、gnorm 5.5e-8、
   ffn 梯度 ~2.8e-8（剩余来自上游 attention 1e-7 级误差传播）。
2. ORV **没有单列 `moe_impl=mask` 分支**，也不需要：生产用 sorted；PyT sorted vs mask
   自身反向有 ~1e-7 差异（Round17），严格对拍以生产 sorted 为基准。
3. padding 的 `index_select` 补齐/截断会略增每个专家的访存；只对 `m%8!=0` 生效。
4. 仍未覆盖的生产项：`amp=fp16` autocast+GradScaler 完整等价（Round19 已实测 PyT amp16
   本身 run-to-run 不确定，loss_ce 极差 1.3e-2）、1.5B 多步/满配置、ce_chunk512 1.5B 严格对拍。

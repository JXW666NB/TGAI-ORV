# Round 22：GlobalAttention 模块对拍 · 定位 3D×2D GEMM 残差（2026-12-21）

> 环境：V100 32GB / torch 2.6.0+cu124 / ORV 1.0.36；配置 config B（d1024/L4/E2/v1024/seq128 B1，
> attn_res + hetero_rope + qk_norm + quantile MoE + post_norm）。全部 fp32、无 dropout。
> 原始证据：`docs/measurements/parity_20261221/r22_*`；汇总：`r22_summary.json`。
> 脚本：`lab/rent/parity_remote/attn_module_parity.py`、`attn_module_localize.py`、`moe_module_probe.py`；
> 本轮临时跑过 `fwd_ablation_probe.py`（r21）与 `parity_15b_fwd.py`（r20）。

## 结论（TL;DR）

1. **找到一个真实且可复现的数值路径问题**：ORV `Tensor` 的 **3D×2D matmul** 会走
   `_matmul_cuda` → 材料化转置 → `_matmul_cuda_nd` → `rt.sgemm`（NN），与 PyTorch
   `F.linear`/`@` 差 **5.35e-7 rel**；而 **2D×2D** 的 `x @ w.T` 走 `gemm_nt`，与 PyTorch
   **逐位相同（0 差）**。attention 的 q/k/v/o 投影都是 3D×2D。
2. **修法**：在 `_attention_qk_norm` / `attention_orv` / `csa_forward` 的投影前把
   `x.reshape(B*Tlen, d)` 扁平为 2D，投影后再 reshape 回 3D（数学完全等价；无权重/结构变化）。
3. **效果（attention 模块层面）**：
   - GlobalAttention 输出 ORV vs PyTorch SDPA：**5.97e-7 → 1.99e-7**（max_rel）；
   - CSA layer0 输出：**5.33e-7 → 2.37–2.52e-7**；
   - 修后 q/k/v 投影与 PyTorch 逐位相同（0），attention 残差只剩 q_norm ~1.2e-7、
     RoPE 表 ~1.2e-7、softmax/SDPA ~2.2e-7 量级。
4. **但全模型 loss_rel 没变**：d1024 B_base 修前 1.525e-6 / 修后 **1.5247e-6**；
   1.5B 低负载前向修后两次 1.858e-6 / 1.939e-6（PyT fp32 自身 run-to-run 约 7.6e-8，
   loss_rel 有 ~0.08e-6 波动；旧记录 1.62e-6 与它们同一量级，**不能**据此说修好了全模型）。
   ⇒ attention 模块只是部分来源；剩余 ~1.5e-6 主要不在 attention 模块，需继续找
   （AttnRes / 残差累积 / RMSNorm/softmax/CE 的 1-ulp 放大 / 其它 3D×2D 用法）。
5. MoE MLP（layer0，同输入同权重）：**1.52e-7 max_rel**；shared expert、router logits 都是
   **逐位 0**，s_all 7.35e-8（sigmoid 1 ulp）、routed 2.06e-7、post_norm 1.58e-7。
   所以 MoE 也不是主因。

## 1. 修前：attention 模块对拍（Round 22 初测）

`attn_module_parity.py`，`r22_attn_module_parity_before_raw.txt`：

| 比较（GlobalAttention 输出，layer3） | max_abs | max_rel | eq_frac |
|---|---:|---:|---:|
| ORV vs PyTorch SDPA（模块实际） | 7.15e-7 | **5.969e-7** | 0.074 |
| ORV vs PyTorch 手工 softmax | 6.26e-7 | 5.223e-7 | 0.070 |
| PyTorch 手工 softmax vs SDPA | 2.38e-7 | 1.990e-7 | 0.138 |
| head_max（QKmax）rel | — | 3.52e-7 | — |

RoPE 表：cos max_abs 5.96e-8（eq 87.9%），sin max_abs 5.96e-8（eq 91.5%）—— 1 ulp。
**用 PyTorch 的 RoPE 表跑 ORV**：仍是 5.969e-7（几乎不变）⇒ 1-ulp RoPE 表不是主因。

### 1.1 模块内逐段（修前）

`attn_module_localize.py`（第一版，3D 路径），关键数字：

- x（输入）与权重与 PyTorch **逐位相同**；PyTorch `q_proj` 的 `F.linear` 与显式 `mm` **逐位相同**；
- ORV 3D 路径 q_proj 4.97–5.80e-7、k_proj 4.11e-7、v_proj 5.31e-7（均 max_rel）；
- 同一组 ORV q/k/v 下：ORV SDPA vs PyTorch SDPA **2.23e-7**；
  PyTorch SDPA vs 手工 softmax 2.24e-7；⇒ **投影 GEMM 的 ~5e-7 是 attention 残差最大项**，
  softmax/SDPA 与 RoPE 各只有 ~2e-7。
- CSA layer0 修前 5.33e-7。

### 1.2 独立复现 3D×2D vs 2D×2D

随机 A(1,128,1024) @ B(1024,1024).T：

| 路径 | max_rel | eq_frac |
|---|---:|---:|
| ORV 3D×2D `@` vs PyTorch `A @ B.T` | **5.349e-7** | 0.104 |
| ORV 2D×2D（flatten 后）`@` vs PyTorch | **0.0** | 1.0 |
| ORV 3D vs ORV 2D | 5.349e-7 | 0.104 |

根因：`python/tgai_go/train/__init__.py::Tensor._matmul_cuda` 的 2D×2D lazy-T 快路
（`gemm_nt`）只在 `self.ndim == 2` 且 `other._lazy_T` 时命中；3D×2D（`self.ndim==3`）
会先 `rt.transpose2d(src._gpu)` 物化，再进 `_matmul_cuda_nd`，最终走 `rt.sgemm`（NN），
因此与 PyTorch 的 cuBLAS 路径不逐位。Round 20 `fp32_gemm_probe` 只测了
`rt.gemm_nt` / 2D 路径（0 差），所以没暴露这一条。

## 2. 修法（本轮 3 文件，已本地提交）

- `v3_train_cli.py::_attention_qk_norm`：q/k/v 用 `x.reshape(B*Tlen, d)` 后再乘；
  out 用 `out.transpose(1,2).reshape(B*Tlen, n_q*d_k)` 乘 `wo.T`；flash 分支同样处理。
- `v3_ops.py::attention_orv`：同上（含 flash 分支）。
- `v3_csa.py::csa_forward`：`wkv`、`wq`、`wk`、`wv`、`wo` 五处投影先 flatten 2D。
- 备份（V100）：`D:\orv_work\orv_1036\python\tgai_go\train\*.bak_r22_flatten2d`。
- 纯等价数学改写；权重量/形状/前向值语义不变；**改变的是 fp32 归约顺序**。

### 2.1 修后 attention 模块（`r22_attn_localize_after_raw.txt`）

| 项（GlobalAttention layer3） | max_rel |
|---|---:|
| q_proj / k_proj / v_proj（ORV vs PyT） | **0（eq 1.0）** |
| q_norm（ORV `rmsnorm_orv` vs PyT RMSNorm，d_k=64） | 1.196e-7 |
| q_rope（ORV 表 vs PyT rope 表） | 1.156e-7 |
| context：ORV SDPA vs PyT SDPA（同 ORV qkv） | 2.231e-7 |
| **GlobalAttention 输出：ORV vs PyT SDPA** | **1.990e-7** |
| PyT 手工 softmax vs SDPA | 2.238e-7 |
| ORV 换 PyT RoPE 表 | 1.990e-7（不变） |
| **CSA layer0：ORV vs PyT 模块** | **2.516e-7**（此前 5.33e-7） |

RoPE 表本身仍是 1 ulp（max_abs 5.96e-8）；修后 attention 残差已是 ~2e-7 量级。

### 2.2 修后 MoE MLP（layer0，同输入同权重；`r22_moe_probe_raw.txt`）

| 段 | max_rel | eq_frac |
|---|---:|---:|
| shared expert（SiTU-GLU） | **0** | 1.0 |
| router logits | **0** | 1.0 |
| s_all（sigmoid） | 7.35e-8 | 0.941 |
| eids | — | 1.0（完全相同） |
| gates（选中集合归一化） | 1.73e-7 | 0.723 |
| routed（`moe_topk_orv`） | 2.06e-7 | 0.706 |
| post_norm | 1.575e-7 | 0.516 |
| **final（ORV vs PyT `ffn(ln2(h))`）** | **1.523e-7** | 0.575 |
| PyT 手工复刻 mask-MoE vs 模块 | 0 | 1.0 |

## 3. 全模型结果（修后）

- d1024 config B（`fwd_ablation_probe.py`，`r22_d1024_ablation_after_raw.txt`）：
  - B_base loss_rel **1.5247e-6**（Round 21：1.525e-6），qk_max_rel 9.99e-7；
  - B_no_attnres 1.447e-6；B_no_hetero 2.155e-6。
  → 与修前持平；attention 误差减半并不改变总 loss_rel。
- 1.5B 低负载前向（B1 seq128，`parity_15b_fwd.py`，`r22_15b_fwd_after_raw.txt`）：
  - 第 1 次：loss_ce_rel **1.858e-6**、loss_total_rel 1.858e-6、aux_rel 6.7e-8、qk max_rel 1.19e-6；
  - 第 2 次：loss_ce_rel **1.939e-6**、qk max_rel 1.47e-6；
  - ORV loss_ce 两次都是 11.805726051330566（确定性）；PyT fp32 两次 11.8057041 / 11.8057032
    （同模型同数据差 9e-7，~7.6e-8 rel；**PyT fp32 在 1.5B 上也不是逐位确定**）。
  - 旧记录 1.616e-6 是单次结果；在 PyT 自身 run-to-run 波动内，**不能**得出修后更好/更坏。
  - 要拿 1e-7 级验收，必须固定 PyTorch 算法（如 `torch.use_deterministic_algorithms(True)`
    或同进程重复取分布），单次 loss_rel 不够。

## 4. 测试

```
C:\Python311\python.exe -m pytest -q tests/test_v3_attention.py tests/test_v3_attention_orv.py \
  tests/test_v3_attention_segmask.py tests/test_v3_csa.py tests/test_v3_layer.py \
  tests/test_v3_ops_rope.py tests/test_v3_ops_situ.py tests/test_v3_pretrain.py tests/test_v3_moe_route.py
→ 60 passed, 1 failed in 1.46s
```
唯一失败：`tests/test_v3_pretrain.py::test_schedule_cfg_and_resume_check` ——
`_sched_cfg` 返回 dict 比测试断言多 `min_lr_ratio` / `total_steps` 两个键；本轮未改
`_sched_cfg`，与 attention flatten 改动无关（未验证基线，但断言差异在调度配置，不在数值路径）。

## 5. 下一步（Round 23）

1. **修后 attention 残余已到 2e-7**：继续压只有 q_norm(1.2e-7)/softmax(2.2e-7)/RoPE(1.2e-7) 的 1-ulp，
   但全模型 loss 不变说明不是主矛盾，优先级降低。
2. **找剩余 ~1.5e-6 的真正来源**：
   - 做 **逐层残差增长探针**：每层 block 输出 ORV vs PyTorch（同输入）；看残差在哪层放大
     （Round 21 的 no_attnres 只降 9%，no_hetero 反升 ⇒ 需逐层看）。
   - 检查其它 **3D×2D matmul** / 4D matmul：`v3_attnres.py` 的 block_attn_res / proj、
     `v3_pretrain.py` 的 aux z-loss (`hn @ router.T` 是 2D) 等。
   - AttnRes / 残差累积、RMSNorm(ln1/ln2/ln_f) 与 CE 的 1-ulp 放大；
   - 若确认是 3D 路径，可像 attention 一样把 `block_attn_res` / 其它路径 flatten 2D（先测再改）。
3. 仍待：1.5B low-load **backward/gnorm/优化器** 对拍；AMP fp16 / sorted / ce_chunk512 /
   grad_ckpt 严格对拍；1.5B 满配置 benchmark（先查 V100 WHEA）。
4. 注意：本轮 flatten 改动是 fp32 归约顺序变化，**是否进入正式版本需要回归 + 重新验收**
   （至少跑全量 pytest + 1.5B 多步 loss/gnorm）；已提交到本地 repo，未发版 / 未推 GitHub。

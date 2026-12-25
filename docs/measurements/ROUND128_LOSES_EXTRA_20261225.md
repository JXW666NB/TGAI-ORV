# R128 — 通用损失函数 / `one_hot` / `normalize`（`losses_extra.py`，torch 对齐）

> 续 op parity 补齐：审计发现 ORV 只有 `cross_entropy`（+ linear_cross_entropy）——**没有任何通用损失**：
> `mse_loss / l1_loss / smooth_l1_loss / huber_loss / nll_loss / kl_div / binary_cross_entropy / bce_with_logits /
> one_hot / normalize` 全缺。用户要求「支持任何架构/扩散模型训练」→ 通用损失是基础。torch 2.13 CPU oracle。

## 1. 新增 `losses_extra.py`（numpy float64 前向 + 解析反向；T / T.functional 导出）

| op | 语义（torch 对齐，含 reduction） |
|---|---|
| `mse_loss(input, target, reduction='mean'|'sum'|'none')` | (x−y)² 归约；梯度对 x/y 都对拍 |
| `l1_loss(...)` | |x−y| 归约（grad = sign(d)/N） |
| `smooth_l1_loss(input, target, beta=1.0, reduction)` | |d|<β → 0.5d²/β；否则 |d|−0.5β；grad d/β 或 sign(d) |
| `huber_loss(input, target, delta=1.0, reduction)` | |d|<δ → 0.5d²；否则 δ(|d|−0.5δ) |
| `nll_loss(input, target, weight=None, ignore_index=-100, reduction)` | input=log-probs [N,C]；target 类别（int64）；支持 weight / ignore_index（被忽略项不贡献 grad 与分母）/ 三种 reduction；target 不可微 |
| `kl_div(input, target, reduction='batchmean'|'sum'|'mean'|'none', log_target=False)` | xlogy(t,t) − t·log p；batchmean / N；支持 log_target；梯度对 input/target 均对拍 |
| `binary_cross_entropy(input, target, weight=None, reduction)` | −(t log x+(1−t) log(1−x))；weight 广播 |
| `binary_cross_entropy_with_logits(input, target, weight=None, reduction, pos_weight=None)` | 稳定式 max(x,0)−x t+log1p(exp(−|x|))；pos_weight：lw=1+(pw−1)t 乘到 loss 与 grad；weight |
| `one_hot(tensor, num_classes=-1)` | 整数张量 → 末维加 num_classes 的 int64 one-hot；num_classes=-1 → max+1；float 报错 |
| `normalize(input, p=2.0, dim=1, eps=1e-12)` | input / max(‖input‖_p, eps)（p=2/1/inf/一般 p）；**显式解析反向** |

## 2. 自审抓到并修的问题

1. **loss 标量 shape 成 (1,)**：`np.ascontiguousarray(np.float32 标量)` 会把 0-d 升成 (1,) → 与 torch 的 0-d 不一致（torch backward 报 shape 错）。
   改：`np.asarray(y, np.float32)` 保留 0-d（4 处：elementwise/nll/kl/weighted）。
2. **`normalize` 零行梯度 nan**：组合式 `t/denom` 在零向量行 x=0 时 `x*x` 的 sqrt 梯度 ∞ → nan；torch 给 0。
   改：显式解析反向 `dx = g/denom − x·Σ(g·x)/denom³`（一般 p 用 dn）并对 `‖x‖<eps` 的零行置 0。
3. **`one_hot`/`nll_loss` 的整数 target 被 `_np(...float32)` 强制成 float** → one_hot 报「需要整数张量」。
   加 `_raw(t)`（不转 float32）给 target / one_hot 用。
4. **`binary_cross_entropy_with_logits` 的 pos_weight 初版有两套重复/错公式** → 探明 torch 语义（无 pos_weight 的 loss/grad × lw）→ 重写为 `base*lw, db*lw`。
5. 测试笔误：kl_div 的 `reduction='mean'` torch 会警告（与 batchmean 不同）；按 torch 值对拍即可。

## 3. 验证（`tests/test_losses_extra_r128.py` **7 passed**；torch 2.13）

- mse / l1：reduction mean/sum/none 前向+梯度（对 x 与 target 都对拍）
- smooth_l1（β=1/0.1/0.05）、huber（δ=1/0.5/0.1）前向+梯度
- nll_loss：对拍（含 ignore_index=-100 → 分母只算有效项；reduction none/sum；weight）
- kl_div：batchmean/sum/mean/none 前向+梯度
- bce：含 weight/sum；bce_with_logits：含 pos_weight（loss=base·lw, grad=(σ−t)·lw 对拍 torch）、weight+sum
- one_hot：值/dtype int64、num_classes=-1；float 输入报错
- normalize：p=2 与 p=1 对拍；**梯度对拍（含零行 0 梯度）**
- 全量：**1750 passed, 114 skipped, 23 failed**（23 = 同一批 pre-existing；较 R127 的 1743 +7 = 新测试）。

## 4. 边界

- CPU numpy host 前向 + 解析反向（CUDA 张量传入 → `to_numpy()` d2h；未在 V100 系统测）。
- 仅 float32 tensor 输入（标签可为 int）；未实现 reduction 之外的 `ignore_index` 组合（如 weight+ignore 同用未系统对拍）。
- `nll_loss` 的 `target` 梯度不传（整数标签）；`bce_with_logits` 的 target 梯度不传（dy=None，torch 对 float target 有梯度但常见不用）。
- `kl_div` 的 `reduction='mean'` 是「按元素均值」（torch 语义，torch 已警告将来改成 batchmean）。
- `normalize` 的 p 一般化梯度用 dn 表达式（未逐 p 对拍 torch，只对 p=2/1 对拍）。
